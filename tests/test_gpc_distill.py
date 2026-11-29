"""GPC tracker by on-policy distillation (gpc/distill.py), on synthetic macmimic teachers (random weights, small widths):
the relaxed teacher loader and its refusals; each policy's goals at its own stride (teacher 1, student 5); the beta
schedule and the drivers, re-drawn only at episode starts; the update overfitting a fixed batch; a tiny run (16 worlds
x 2 steps, 3 iterations) whose checkpoints load in evaluate.py's policy construction path. At most 16 worlds and a few
simulator steps each."""

import csv
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SMALL = ["--enc_hidden", "64,32", "--dec_hidden", "64,32"]  # the student's widths in these tests
T_WALL = 600.0  # the synthetic teacher's training wall time (s)

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "lafan1_g1").is_dir(),
                                reason="data/lafan1_g1 is missing: run tools/download_data.sh")  # fmt: skip


@pytest.fixture(autouse=True)
def _keep_precision():
    """The trainer sets the global matmul precision: restore it for the other tests of the session."""
    from supermimic_mlx import networks

    dt, ln = networks.COMPUTE_DTYPE, networks.LN_LOWP
    yield
    networks.set_compute_dtype(dt)
    networks.set_ln_lowp(ln)


def _teacher_args(**kw) -> dict:
    """A macmimic run's arguments (stride 1, reference skip) at small widths, precision resolved as train.py saves it."""
    from supermimic_mlx.train_args import parse_args

    a = vars(parse_args(["--preset", "macmimic", "--enc_hidden", "32,32", "--dec_hidden", "32,32"]))
    a.update(precision="bf16", **kw)
    return a


def _save_teacher(d: Path, args: dict | None = None, arrays_of: dict | None = None, it: int = 100) -> Path:
    """A synthetic teacher run directory: random weights of the policy ``arrays_of`` (default ``args``) builds, saved
    with ``args`` as train.py saves a checkpoint."""
    from supermimic_mlx.checkpoint import save_tree
    from supermimic_mlx.networks import policy_from_args
    from supermimic_mlx.optim import flat

    args = args or _teacher_args()
    pi = policy_from_args(arrays_of or args, 99, 730, 29)  # 99-wide frames, 10 goal frames of 73
    d.mkdir(parents=True, exist_ok=True)
    meta = {"iteration": it, "wall_time": T_WALL, "sim_steps": 0, "args": args, "saved_at": "2026-11-29 00:00:00"}
    save_tree(str(d / f"ckpt_{it:06d}"), {"pi": flat(pi.parameters()), "meta": meta})
    return d


@pytest.fixture(scope="module")
def lib():
    from supermimic_mlx.kinematics import Kinematics
    from supermimic_mlx.motion import MotionLib
    from supermimic_mlx.robots import g1
    from supermimic_mlx.sim import XiLayout

    kin = Kinematics()
    return kin, MotionLib.from_dir(g1.MOTION_DIR, kin, g1.load_motion), XiLayout()


@pytest.fixture(scope="module")
def teacher_dir(tmp_path_factory):
    mx.random.seed(1)
    return _save_teacher(tmp_path_factory.mktemp("teacher"))


def _collector(lib, teacher_dir, n: int = 8):
    from supermimic_mlx import networks
    from supermimic_mlx.gpc.distill import Collector, Teacher, load_teacher, parse_args
    from supermimic_mlx.mdp import MDP
    from supermimic_mlx.networks import policy_from_args

    kin, motion, layout = lib
    args = parse_args(["--teacher", str(teacher_dir), "--num_envs", str(n), "--sim_threads", "2", *SMALL])
    networks.set_compute_dtype(mx.bfloat16)  # the student's precision (gpc_tracker: bf16), as main sets it
    teacher = Teacher(load_teacher(args.teacher)[1], motion, kin, layout)
    mdp = MDP(kin, motion, layout.dim, proprio_only=args.pi_proprio_only, goal_robot_relative=args.goal_robot_relative)
    pi = policy_from_args(vars(args), mdp.obs_dim, motion.goal_dim(args.goal_frames), 29)
    mx.eval(pi.parameters())
    return Collector(args, teacher, pi, mdp, motion, layout), args


def test_teacher_loader_takes_a_macmimic_checkpoint_and_refuses_arrays_that_do_not_match(lib, tmp_path):
    from supermimic_mlx.checkpoint import save_tree
    from supermimic_mlx.gpc.distill import Teacher, load_teacher
    from supermimic_mlx.optim import flat

    kin, motion, layout = lib
    d = _save_teacher(tmp_path / "ok")
    path, ck, info = load_teacher(str(d))  # a run directory: its newest checkpoint
    assert path == str((d / "ckpt_000100").resolve())
    assert info["sha256"] == hashlib.sha256((d / "ckpt_000100.safetensors").read_bytes()).hexdigest()
    assert (info["iteration"], info["wall_time"], info["preset"]) == (100, T_WALL, "macmimic")
    assert load_teacher(str(d / "ckpt_000100.safetensors"))[0] == path
    t = Teacher(ck, motion, kin, layout)
    assert (t.mdp.obs_dim, t.K, t.H, t.stride) == (99, 10, 10, 1) and t.pi.ref_off is not None
    assert not t.mdp.proprio_only and not t.mdp.goal_robot_relative
    live = flat(t.pi.parameters())
    assert set(live) == set(ck["pi"])
    assert all(np.array_equal(np.array(live[k]), np.array(v)) for k, v in ck["pi"].items())

    wrong = _save_teacher(tmp_path / "wrong", arrays_of=_teacher_args(enc_hidden="32,16"))  # args say 32,32
    with pytest.raises(SystemExit, match="do not fit"):
        Teacher(load_teacher(str(wrong))[1], motion, kin, layout)
    missing = load_teacher(str(d))[1]
    missing["pi"].pop("dec.layers.0.bias")
    with pytest.raises(SystemExit, match="do not match"):
        Teacher(missing, motion, kin, layout)
    (tmp_path / "nopi").mkdir()
    save_tree(str(tmp_path / "nopi" / "ckpt_000001"), {"wm": {"w": mx.zeros(2)}, "meta": {"args": _teacher_args()}})
    with pytest.raises(SystemExit, match="no policy"):
        load_teacher(str(tmp_path / "nopi"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no ckpt_NNNNNN"):
        load_teacher(str(tmp_path / "empty"))


def test_each_policy_gets_the_goals_of_its_own_stride(lib, teacher_dir):
    from supermimic_mlx.mdp import unflatten_state

    col, args = _collector(lib, teacher_dir)
    motion, env, T = lib[1], col.env, col.teacher
    assert (args.goal_stride, T.stride, motion.goal_stride) == (5, 1, 5)
    for k in range(3):
        S, f = unflatten_state(mx.array(env.state_flat())), mx.array(env.f.astype(np.int32))
        want = {}
        for name, mdp, stride in (("t", T.mdp, 1), ("s", col.mdp, 5), ("t5", T.mdp, 5), ("s1", col.mdp, 1)):
            motion.goal_stride = stride
            want[name] = np.array(mdp.goal(S, f, 10))
        clean = np.array(T.mdp.obs(S, mx.array(env.a_prev), mx.array(env.xi), f))
        motion.goal_stride = 3 if k != 1 else 5  # a stray value at the trace (first step) and after: never read
        r = col.step(beta=1.0)
        assert motion.goal_stride == 5  # the student's, after a step
        assert np.abs(np.array(r["goal_teacher"]) - want["t"]).max() < 1e-4
        assert np.abs(np.array(r["goal"]) - want["s"]).max() < 1e-4
        assert np.abs(want["t"] - want["t5"]).max() > 1e-2 and np.abs(want["s"] - want["s1"]).max() > 1e-2
        assert np.abs(np.array(col.t_hist)[:, -1] - clean).max() < 1e-5  # the teacher's frame: no observation noise
        label = np.clip(np.array(T.pi(col.t_hist, r["goal_teacher"])), -20, 20)
        assert np.abs(np.array(r["label"]) - label).max() < 1e-3
        dev = r["action"] - np.array(r["label"])  # all teacher-driven: its action + 0.1 N(0, 1)
        assert r["teacher_drives"].all() and 0 < np.abs(dev).max() < 0.6 and 0.05 < dev.std() < 0.15


def test_beta_schedule_and_drivers_redrawn_only_at_episode_starts(lib, teacher_dir):
    from supermimic_mlx.gpc.distill import beta_at, redraw_drivers

    assert [beta_at(i, 100) for i in (0, 25, 100, 150)] == [1.0, 0.75, 0.0, 0.0] and beta_at(0, 0) == 0.0
    assert all(beta_at(i, 100) - beta_at(i + 1, 100) == pytest.approx(0.01) for i in range(100))
    rng = np.random.default_rng(0)
    drv, fresh = np.array([True, False] * 4), np.array([True] * 4 + [False] * 4)
    assert np.array_equal(redraw_drivers(drv, fresh, 1.0, rng), np.where(fresh, True, drv))
    assert np.array_equal(redraw_drivers(drv, fresh, 0.0, rng), np.where(fresh, False, drv))
    assert abs(redraw_drivers(np.zeros(20000, bool), np.ones(20000, bool), 0.3, rng).mean() - 0.3) < 0.02

    col, _ = _collector(lib, teacher_dir, n=16)
    col.step(1.0)  # every world starts an episode: all teacher-driven
    assert col.teacher_drives.all()
    for restart in ([0, 1, 2], [3], [4, 5, 6, 7]):
        col.env.reset(np.array(restart))  # these worlds start a new episode at the next step
        before, fresh = col.teacher_drives.copy(), col.env.ep_step == 0
        r = col.step(0.0)
        drv = r["teacher_drives"]
        assert fresh[restart].all() and np.array_equal(drv[~fresh], before[~fresh]) and not drv[fresh].any()
        a_s = np.array(col.student(r["hist"], r["goal"]))  # the student's action (its normalizers of this step)
        own = np.where(drv[:, None], np.array(r["label"]), a_s)
        assert np.abs(r["action"] - own).max() < 0.6  # each world executes its driver's action + noise
        assert np.abs(np.array(r["label"]) - a_s)[~drv].max() > 1.0  # (and the two differ: the test can tell)
    assert col.teacher_drives.sum() <= 16 - 8  # (fewer if an episode also ended on its own)


def test_the_update_overfits_a_fixed_batch():
    from supermimic_mlx import networks
    from supermimic_mlx.gpc.distill import Learner, parse_args
    from supermimic_mlx.networks import policy_from_args

    networks.set_compute_dtype(mx.bfloat16)
    mx.random.seed(0)
    args = parse_args(["--teacher", "x", "--enc_hidden", "64,32", "--dec_hidden", "256,128"])  # the default step size
    pi = policy_from_args(vars(args), 93, 730, 29)
    r = np.random.default_rng(0)
    h = mx.array(r.normal(size=(256, 10, 93)).astype(np.float32))
    g = mx.array(r.normal(size=(256, 730)).astype(np.float32))
    y = mx.array(r.normal(size=(256, 29)).astype(np.float32))  # random targets: the decoder memorizes them
    pi.obs_norm.update(h)
    pi.goal_norm.update(g)
    norms = {k: np.array(v) for k, v in pi.parameters()["obs_norm"].items()}
    lrn = Learner(pi, args.lr)
    rows = [lrn.update(h, g, y) for _ in range(200)]
    mx.eval(rows)
    rows = np.array(mx.stack(rows))
    final = float(((pi(h, g) - y) ** 2).mean())
    assert rows[0, 0] == pytest.approx(float((np.array(y) ** 2).mean()), rel=0.05)  # the decoder starts near 0
    assert final < rows[0, 0] / 10, (rows[0, 0], final)
    assert (rows[:, 2] == 0).all() and int(lrn.opt.state["t"].item()) == 200
    assert all(np.array_equal(norms[k], np.array(v)) for k, v in pi.parameters()["obs_norm"].items())  # frozen


def test_a_tiny_run_writes_checkpoints_that_evaluate_loads(lib, teacher_dir, tmp_path, capsys):
    from supermimic_mlx.checkpoint import load_tree
    from supermimic_mlx.evaluate import run_options
    from supermimic_mlx.gpc.distill import main
    from supermimic_mlx.mdp import MDP
    from supermimic_mlx.networks import policy_from_args
    from supermimic_mlx.optim import flat, unflat

    d = tmp_path / "run"
    main(["--teacher", str(teacher_dir), "--log_dir", str(d), "--num_envs", "16", "--rollout_steps", "2",
          "--iterations", "3", "--ckpt_every", "1", "--log_every", "1", "--buffer", "48", "--batch", "16", "--updates",
          "2", "--beta_iters", "2", "--sim_threads", "2", *SMALL])  # fmt: skip
    for it in (1, 2, 3):
        assert (d / f"ckpt_{it:06d}.safetensors").exists() and (d / f"ckpt_{it:06d}.json").exists()
    assert (d / "done").read_text().strip() == "3"
    saved = json.loads((d / "args.json").read_text())
    t_path = str((teacher_dir / "ckpt_000100").resolve())
    assert saved["ckpt_every"] == 1 and saved["preset"] == "gpc_tracker" and saved["teacher"] == t_path
    rows = list(csv.DictReader(open(d / "train_log.csv")))
    assert [int(r["iteration"]) for r in rows] == [1, 2, 3] and [float(r["beta"]) for r in rows] == [1.0, 0.5, 0.0]
    for r in rows:
        assert math.isfinite(float(r["loss"])) and float(r["loss"]) > 0 and int(r["nonfinite"]) == 0, r
        assert 1.0 <= float(r["tok_ppl"]) <= 2401.0 and 0.0 <= float(r["extreme_frac"]) <= 1.0, r
    assert [int(r["samples"]) for r in rows] == [32, 48, 48] and [int(r["sim_steps"]) for r in rows] == [32, 64, 96]
    assert float(rows[0]["teacher_share"]) == 1.0
    assert len([x for x in capsys.readouterr().out.splitlines() if x.startswith("it ")]) == 3

    ck = load_tree(str(d / "ckpt_000003"))
    meta, a_ = ck["meta"], ck["meta"]["args"]
    assert meta["iteration"] == 3 and meta["sim_steps"] == 96 and meta["saved_at"]
    assert meta["wall_time"] >= T_WALL and meta["teacher_wall_time"] == T_WALL
    assert meta["wall_time"] == pytest.approx(T_WALL + meta["distill_wall_time"]) and meta["distill_wall_time"] > 0
    assert meta["teacher"]["path"] == t_path
    sha = hashlib.sha256((teacher_dir / "ckpt_000100.safetensors").read_bytes()).hexdigest()
    assert meta["teacher"]["sha256"] == sha
    assert a_["pi_fsq"] == "16x7" and a_["pi_proprio_only"] and a_["goal_robot_relative"] and a_["self_collision"]
    assert (a_["goal_stride"], a_["precision"], a_["pi_ref_skip"], a_["enc_hidden"]) == (5, "bf16", False, "64,32")
    # evaluate.py's construction of the policy (Evaluator.evaluate)
    kin, motion, layout = lib
    proprio_only, robot_relative, _ = run_options(a_)
    mdp = MDP(kin, motion, layout.dim, proprio_only=proprio_only, goal_robot_relative=robot_relative)
    pi = policy_from_args(a_, mdp.obs_dim, motion.goal_dim(a_["goal_frames"]), 29)
    assert set(flat(pi.parameters())) == set(ck["pi"])
    pi.update(unflat(ck["pi"]))
    a = np.array(pi(mx.zeros((4, a_["hist"], 93)), mx.zeros((4, 730))))
    assert a.shape == (4, 29) and np.isfinite(a).all() and pi.codes(mx.zeros((4, 730))).shape == (4, 16)
    first = load_tree(str(d / "ckpt_000001"))["pi"]
    assert not np.array_equal(np.array(first["dec.layers.0.weight"]), np.array(ck["pi"]["dec.layers.0.weight"]))
    assert float(ck["pi"]["obs_norm.count"].item()) > 0  # the average carries the normalizers


def test_defaults_are_the_gpc_tracker_with_the_distillation_settings():
    from supermimic_mlx.gpc.distill import parse_args

    a = vars(parse_args(["--teacher", "x"]))
    expect = dict(preset="gpc_tracker", num_envs=4096, rollout_steps=8, buffer=1 << 20, updates=8, batch=4096, lr=3e-4,
                  beta_iters=100, action_noise=0.1, iterations=1500, ckpt_every=50, pi_ema=0.99, log_every=10,
                  count_teacher_time=True, seed=0, pi_fsq="16x7", pi_proprio_only=True, goal_robot_relative=True,
                  self_collision=True, goal_stride=5, pi_ref_skip=False, precision="bf16")  # fmt: skip
    assert {k: a[k] for k in expect} == expect
    with pytest.raises(SystemExit):
        parse_args([])  # no --teacher
