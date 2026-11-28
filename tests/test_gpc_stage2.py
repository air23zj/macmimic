"""GPC Stage 2 trainer (gpc/stage2.py): a tiny prior (d_model 64, 1 layer, 2 heads; 32 worlds x 8 steps, minibatches
of 64, 2 iterations) trained in subprocesses on a genuine GPC Stage 1 teacher made in the fixture with the golden run's
sizes (tests/data/train_golden.json); the refusal of a teacher without the GPC options; resume (the saved arrays after
resume + 0 iterations, and a continued iteration); the collector's records and the frozen teacher, in process; the
normalizer update of each minibatch before it is normalized; the presets."""

import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / "tests" / "data" / "train_golden.json").read_text())
assert GOLDEN["args"][:2] == ["--preset", "macmimic"]
SIZE = GOLDEN["args"][2:]  # the golden run's shrunk sizes (14 iterations, the last checkpoint ckpt_000014)
TEACHER_CKPT = "ckpt_000014"
UPDATES = 4  # minibatches per iteration: 32 worlds x 8 steps / 64
TINY = ["--d_model", "64", "--ff", "128", "--layers", "1", "--heads", "2", "--num_envs", "32", "--rollout_steps", "8",
        "--minibatch", "64", "--iterations", "2", "--ckpt_every", "1", "--sim_threads", "2"]  # fmt: skip
GZ = 2 * 29 + 3 + 2  # the gravity z channel of the 93-wide frame (q, qd, body angular velocity, gravity, a_prev)
COLS = ("loss", "ce", "ppl", "acc", "acc0", "acc1", "acc2", "acc3", "grad_norm", "grad_clipped", "nonfinite", "fail_rate",
        "term_frac", "episodes", "ms_collect", "ms_train", "it_per_s")  # fmt: skip
CODE_COLS = ("tok_ppl", "tok_ppl_min", "tok_entropy_ratio", "code_distinct", "extreme_frac", "levels_used")

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "lafan1_g1").is_dir(),
                                reason="data/lafan1_g1 is missing: run tools/download_data.sh")  # fmt: skip


def _run(*cmd, ok: bool = True) -> subprocess.CompletedProcess:
    done = subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=600)
    if ok:
        assert done.returncode == 0, done.stderr[-3000:]
    return done


def _stage2(*args, ok: bool = True) -> subprocess.CompletedProcess:
    return _run("supermimic_mlx.gpc.stage2", "--preset", "supergpc_prior", *args, ok=ok)


def _load(path):
    from supermimic_mlx.checkpoint import load_tree

    return load_tree(str(path))


@pytest.fixture(scope="module")
def teacher(tmp_path_factory):
    """A genuine GPC tracker run (the gpc_tracker preset at the golden run's sizes, a few seconds)."""
    d = tmp_path_factory.mktemp("teacher")
    _run("supermimic_mlx.train", "--preset", "gpc_tracker", *SIZE, "--log_dir", str(d))
    assert (d / f"{TEACHER_CKPT}.safetensors").exists()
    return d


@pytest.fixture(scope="module")
def run(teacher, tmp_path_factory):
    d = tmp_path_factory.mktemp("prior")
    return d, _stage2("--teacher", str(teacher), *TINY, "--log_dir", str(d)).stdout


def test_tiny_run_writes_checkpoints_and_a_finite_log(run, teacher):
    d, stdout = run
    for it in (1, 2):
        assert (d / f"ckpt_{it:06d}.safetensors").exists() and (d / f"ckpt_{it:06d}.json").exists()
    rows = list(csv.DictReader(open(d / "train_log.csv")))
    assert [int(r["iteration"]) for r in rows] == [1, 2]
    for r in rows:
        assert all(math.isfinite(float(r[k])) for k in COLS), r
        assert float(r["nonfinite"]) == 0.0
        assert float(r["loss"]) > 0 and float(r["ce"]) > 0 and float(r["grad_norm"]) > 0, r
        assert float(r["ppl"]) == pytest.approx(math.exp(float(r["ce"])), rel=1e-4)
        assert all(0.0 <= float(r[k]) <= 1.0 for k in ("acc", "acc0", "acc1", "acc2", "acc3", "fail_rate")), r
        assert int(r["examples"]) == int(r["iteration"]) * 32 * 8
    assert all(math.isfinite(float(rows[0][k])) for k in CODE_COLS), rows[0]  # code statistics every 10 iterations
    assert 1.0 <= float(rows[0]["tok_ppl"]) <= 2401.0
    assert all(math.isnan(float(rows[1][k])) for k in CODE_COLS), rows[1]
    lines = [x for x in stdout.splitlines() if x.startswith("it ")]
    assert len(lines) == 2 and all("loss " in x and "ppl " in x for x in lines)
    assert (d / "done").read_text().strip() == "2"

    ck = _load(d / "ckpt_000002")
    meta = ck["meta"]
    assert meta["stage"] == 2 and meta["iteration"] == 2 and meta["wall_time"] > 0 and meta["examples"] == 2 * 256
    assert meta["args"]["d_model"] == 64 and meta["args"]["preset"] == "supergpc_prior"
    assert meta["teacher"]["path"] == str((teacher / TEACHER_CKPT).resolve())
    norm = meta["obs_norm"]
    assert norm["updates"] == 2 * UPDATES and len(norm["mean"]) == len(norm["var"]) == 93
    assert int(ck["opt"]["step"].item()) == 2 * UPDATES
    assert ck["prior"]["enc1.weight"].shape == (64, 93) and ck["prior"]["head.weight"].shape == (2401, 64)
    assert any(k.endswith(".m") for k in ck["opt"]) and any(k.endswith(".v") for k in ck["opt"])


def test_teacher_arrays_unchanged_after_a_run(run, teacher):
    from supermimic_mlx.gpc.stage2 import arrays_digest

    meta = json.loads((run[0] / "ckpt_000002.json").read_text())
    pi = _load(teacher / TEACHER_CKPT)["pi"]
    assert any(k.startswith("obs_norm.") for k in pi) and any(k.startswith("goal_norm.") for k in pi)
    assert meta["teacher"]["digest"] == arrays_digest(pi)  # the live teacher's arrays when the checkpoint was written
    raw = (teacher / f"{TEACHER_CKPT}.safetensors").read_bytes()
    assert meta["teacher"]["sha256"] == hashlib.sha256(raw).hexdigest()


def _copy_teacher(teacher, dst: Path, edit) -> Path:
    dst.mkdir()
    for ext in (".safetensors", ".json"):
        shutil.copy(teacher / f"{TEACHER_CKPT}{ext}", dst / f"{TEACHER_CKPT}{ext}")
    meta = json.loads((dst / f"{TEACHER_CKPT}.json").read_text())
    edit(meta["args"])
    (dst / f"{TEACHER_CKPT}.json").write_text(json.dumps(meta))
    return dst


def test_a_teacher_without_the_gpc_options_is_refused(teacher, tmp_path):
    from supermimic_mlx.gpc.stage2 import load_teacher

    no_fsq = _copy_teacher(teacher, tmp_path / "no_fsq", lambda a: a.pop("pi_fsq"))
    done = _stage2("--teacher", str(no_fsq), *TINY, "--log_dir", str(tmp_path / "out"), ok=False)
    assert done.returncode != 0
    assert "pi_fsq" in done.stderr and "GPC" in done.stderr, done.stderr[-2000:]
    assert not list(tmp_path.glob("out/ckpt_*"))

    no_proprio = _copy_teacher(teacher, tmp_path / "no_proprio", lambda a: a.update(pi_proprio_only=False))
    with pytest.raises(SystemExit, match="pi_proprio_only"):
        load_teacher(str(no_proprio))
    wrong_fsq = _copy_teacher(teacher, tmp_path / "wrong_fsq", lambda a: a.update(pi_fsq="8x5"))
    with pytest.raises(SystemExit, match="pi_fsq"):
        load_teacher(str(wrong_fsq / TEACHER_CKPT))
    ref_skip = _copy_teacher(teacher, tmp_path / "ref_skip", lambda a: a.update(pi_ref_skip=True))
    with pytest.raises(SystemExit, match="pi_ref_skip"):
        load_teacher(str(ref_skip))
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no ckpt_NNNNNN"):
        load_teacher(str(tmp_path / "empty"))
    path, ck, info = load_teacher(str(teacher))  # a run directory: its newest checkpoint
    assert path == str((teacher / TEACHER_CKPT).resolve()) and "pi" in ck and info["iteration"] == 14


def test_resume_plus_zero_iterations_saves_the_restored_state(run, tmp_path):
    d = run[0]
    _stage2("--resume", str(d), *TINY, "--log_dir", str(tmp_path))  # --iterations 2: nothing left to train
    a, b = _load(d / "ckpt_000002"), _load(tmp_path / "ckpt_000002")
    for group in ("prior", "opt"):
        assert set(a[group]) == set(b[group]), group
        for k, v in a[group].items():
            assert v.dtype == b[group][k].dtype and np.array_equal(np.array(v), np.array(b[group][k])), k
    ma, mb = a["meta"], b["meta"]
    assert mb["obs_norm"] == ma["obs_norm"]  # float64 statistics, exact through the JSON
    assert mb["iteration"] == 2 and mb["examples"] == ma["examples"]
    assert {k: v for k, v in mb["teacher"].items() if k != "pinned"} == {
        k: v for k, v in ma["teacher"].items() if k != "pinned"
    }
    assert (
        mb["teacher"]["pinned"] == str((tmp_path / "teacher" / TEACHER_CKPT).resolve())
        and mb["corpus_fp"] == ma["corpus_fp"]
    )
    assert mb["wall_time"] >= ma["wall_time"]


def test_resume_continues_from_the_saved_prior_optimizer_and_normalizer(run, tmp_path):
    d = run[0]
    _stage2("--resume", str(d), *TINY, "--iterations", "3", "--log_dir", str(tmp_path))
    a, c = _load(d / "ckpt_000002"), _load(tmp_path / "ckpt_000003")
    assert c["meta"]["iteration"] == 3 and c["meta"]["examples"] == 3 * 256
    assert c["meta"]["wall_time"] > a["meta"]["wall_time"]  # cumulative across the resume
    assert int(c["opt"]["step"].item()) == 3 * UPDATES  # AdamW's step count continues (a fresh optimizer: 4)
    assert c["meta"]["obs_norm"]["updates"] == 3 * UPDATES
    # 4 more EMA steps from the restored statistics: the gravity-z mean (about -1 per frame) keeps growing in magnitude
    # (about 1.5 x the saved one; a fresh normalizer would give about 0.5 x)
    ratio = c["meta"]["obs_norm"]["mean"][GZ] / a["meta"]["obs_norm"]["mean"][GZ]
    assert ratio > 1.0, ratio
    assert not np.array_equal(np.array(a["prior"]["enc1.weight"]), np.array(c["prior"]["enc1.weight"]))
    rows = list(csv.DictReader(open(tmp_path / "train_log.csv")))
    assert [int(r["iteration"]) for r in rows] == [3]


def test_resume_with_no_recipe_flags_keeps_the_saved_arguments(teacher, tmp_path):
    d = tmp_path / "run"
    recipe = ["--preset", "gpc_prior", "--seed", "5", "--lr", "3e-4", "--minibatch", "128", "--val_percent", "20",
              "--label_smoothing", "0.02", "--no-bf16_linears"]  # fmt: skip
    _run("supermimic_mlx.gpc.stage2", "--teacher", str(teacher), *TINY, *recipe, "--log_dir", str(d))
    from supermimic_mlx.gpc.stage2 import parse_args

    saved = json.loads((d / "ckpt_000002.json").read_text())["args"]
    resumed = vars(parse_args(["--resume", str(d), "--log_dir", str(d), "--iterations", "3"], saved))
    assert resumed == dict(saved, iterations=3, resume=str(d))  # checked first: a regression must not run full size
    out = _run("supermimic_mlx.gpc.stage2", "--resume", str(d), "--log_dir", str(d), "--iterations", "3").stdout
    a = json.loads((d / "ckpt_000002.json").read_text())
    c = json.loads((d / "ckpt_000003.json").read_text())
    assert [a["args"][k] for k in ("preset", "seed", "lr", "val_percent")] == ["gpc_prior", 5, 3e-4, 20]
    assert c["args"] == dict(a["args"], iterations=3, resume=str(d))
    assert "changed by the command line: iterations 2 -> 3" in out
    assert int(_load(d / "ckpt_000003")["opt"]["step"].item()) == 3 * 2  # minibatches of 128: 2 updates per iteration
    assert c["obs_norm"]["updates"] == 3 * 2
    assert [int(r["iteration"]) for r in csv.DictReader(open(d / "train_log.csv"))] == [1, 2, 3]  # appended
    assert (d / "done").read_text().strip() == "3"


def test_resume_refuses_a_changed_seed_preset_split_or_architecture(run, tmp_path):
    from supermimic_mlx.gpc.stage2 import parse_args

    d = run[0]
    done = _run("supermimic_mlx.gpc.stage2", "--resume", str(d), "--seed", "7", "--log_dir", str(tmp_path / "out"),
                ok=False)  # fmt: skip
    assert done.returncode != 0 and "--seed 7 (saved: 1)" in done.stderr, done.stderr[-2000:]
    assert not list(tmp_path.glob("out/ckpt_*"))
    saved = json.loads((d / "ckpt_000002.json").read_text())["args"]
    for flags in (["--preset", "gpc_prior"], ["--val_percent", "20"], ["--d_model", "128"], ["--heads", "4"]):
        with pytest.raises(SystemExit):
            parse_args(["--resume", str(d), *flags], saved)
    a = vars(parse_args(["--resume", str(d), "--iterations", "9", "--ckpt_every", "3", "--lr", "2e-4"], saved))
    assert (a["iterations"], a["ckpt_every"], a["lr"]) == (9, 3, 2e-4)
    same = lambda x: {k: v for k, v in x.items() if k not in ("iterations", "ckpt_every", "lr", "resume")}  # noqa: E731
    assert same(a) == same(saved)


def test_collector_records_noisy_frames_and_teacher_tokens_and_keeps_the_teacher(teacher):
    from supermimic_mlx import networks
    from supermimic_mlx.gpc.stage2 import Collector, load_teacher
    from supermimic_mlx.gpc.tokens import codes_to_tokens
    from supermimic_mlx.kinematics import Kinematics
    from supermimic_mlx.mdp import unflatten_state
    from supermimic_mlx.motion import MotionLib
    from supermimic_mlx.optim import flat
    from supermimic_mlx.robots import g1
    from supermimic_mlx.sim import XiLayout

    networks.set_compute_dtype(None)
    _, ck, _ = load_teacher(str(teacher))
    kin = Kinematics()
    motion = MotionLib.from_dir(g1.MOTION_DIR, kin, g1.load_motion)
    train_ids, _ = motion.split(10)
    col = Collector(ck, motion, kin, XiLayout(), train_ids, num_envs=8, seed=3, sim_threads=2)
    env, mdp, pi = col.env, col.mdp, col.pi
    assert mdp.obs_dim == 93 and not env.eval_mode and env.randomize and env.reset_noise and env.uniform_bins
    assert env.max_episode_steps == 500 and (mdp.cfg.term_height, mdp.cfg.term_tilt) == (0.25, 0.8)
    assert np.isin(motion.clip_id_np[env.f], train_ids).all()
    noise = np.array(mdp.obs_noise)
    for _ in range(3):
        s, f = mx.array(env.state_flat()), mx.array(env.f.astype(np.int32))
        S = unflatten_state(s)
        clean = np.array(mdp.obs(S, mx.array(env.a_prev), mx.array(env.xi), f))
        codes = pi.codes(mdp.goal(S, f, col.K))
        fresh, before = env.ep_step == 0, np.array(col.hist)
        r = col.step()
        o, h = r["obs"], np.array(col.hist)
        assert o.shape == (8, 93) and o.dtype == np.float32 and np.isfinite(o).all()
        assert (np.abs(o - clean) <= noise + 1e-5).all() and np.abs(o - clean).max() > 0  # the noisy newest frame
        assert np.array_equal(h[:, -1], o)
        assert np.array_equal(h[fresh], np.broadcast_to(o[fresh][:, None], h[fresh].shape))  # 10 copies at a start
        assert np.array_equal(h[~fresh][:, :-1], before[~fresh][:, 1:])  # shifted in otherwise
        assert np.array_equal(r["tokens"], np.array(codes_to_tokens(codes)))
        a_ref = np.clip(np.array(pi(col.hist, None, z=codes / 3)), -20, 20)  # the decoder on the encoder's codes
        assert np.abs(r["action"] - a_ref).max() < 1e-3 and np.abs(r["action"]).max() <= 20
    obs, tok, stats = col.collect(4)
    assert obs.shape == (4, 8, 93) and obs.dtype == np.float32 and np.isfinite(obs).all()
    assert tok.shape == (4, 8, 4) and tok.dtype == np.int32 and tok.min() >= 0 and tok.max() <= 2400
    assert 0.0 <= stats["fail_rate"] <= 1.0 and stats["episodes"] >= 0
    live, saved = flat(pi.parameters()), _load(teacher / TEACHER_CKPT)["pi"]
    assert set(live) == set(saved)
    assert all(np.array_equal(np.array(live[k]), np.array(saved[k])) for k in saved)  # normalizers included


def test_each_minibatch_updates_the_normalizer_before_it_is_normalized():
    from supermimic_mlx.gpc.prior import CodePrior, ObsNorm
    from supermimic_mlx.gpc.stage2 import Learner
    from supermimic_mlx.optim import flat

    mx.random.seed(0)
    prior = CodePrior(obs_dim=7, d_model=16, ff=32, layers=1, heads=2, dropout=0.0)
    r = np.random.default_rng(0)
    x = (r.normal(size=(64, 7)) * 3 + 2).astype(np.float32)
    y = r.integers(0, 2401, (64, 4)).astype(np.int32)
    perm, ref, want = np.random.default_rng(5).permutation(64), ObsNorm(7), []
    own, prior.obs_norm = prior.obs_norm, ref
    for i in range(0, 64, 16):
        idx = perm[i : i + 16]
        ref.update(x[idx])
        want.append(float(prior.loss(mx.array(x[idx]), mx.array(y[idx]))[0]))
    prior.obs_norm = own
    lrn = Learner(prior, lr=0.0)  # lr 0: the parameters stay, each loss depends on the normalizer alone
    table = lrn.train_pass(x, y, np.random.default_rng(5), 16)
    assert table.shape == (4, 8)
    assert np.allclose(table[:, 0], want, rtol=1e-5, atol=1e-6), (table[:, 0], want)
    assert own.updates == 4 and own.mean.dtype == np.float64
    assert np.array_equal(own.mean, ref.mean) and np.array_equal(own.var, ref.var)
    assert int(lrn.opt.state["step"].item()) == 4

    lrn2 = Learner(prior, lr=1e-3, opt_state=flat(lrn.opt.state))  # restored moments and step count, a new step size
    w0 = np.array(prior.enc1.weight)
    lrn2.train_pass(x, y, np.random.default_rng(6), 32)
    assert int(lrn2.opt.state["step"].item()) == 6 and not np.array_equal(np.array(prior.enc1.weight), w0)
    assert float(lrn2.opt.learning_rate.item()) == pytest.approx(1e-3)


def test_presets_hold_super_gpc_settings():
    from supermimic_mlx.gpc.stage2 import PRESETS, parse_args

    assert set(PRESETS) == {"supergpc_prior", "gpc_prior"}
    a = vars(parse_args(["--teacher", "x"]))
    assert a["preset"] == "supergpc_prior"
    expect = dict(num_envs=1024, rollout_steps=64, minibatch=1024, lr=1e-4, beta1=0.9, beta2=0.999, adam_eps=1e-8,
                  weight_decay=0.01, grad_clip=100.0, label_smoothing=0.01, dropout=0.1, d_model=1024, ff=4096,
                  layers=3, heads=8, val_percent=10, bf16_linears=True, action_noise=1e-4, episode_steps=500,
                  ckpt_every=500, code_stats_every=10, seed=1)  # fmt: skip
    assert {k: a[k] for k in expect} == expect
    assert vars(parse_args(["--preset", "gpc_prior", "--teacher", "x"])) == dict(a, preset="gpc_prior")
    with pytest.raises(SystemExit):
        parse_args([])  # neither --teacher nor --resume


def test_a_nonfinite_minibatch_skips_the_update_and_is_counted():
    from supermimic_mlx.gpc.prior import CodePrior
    from supermimic_mlx.gpc.stage2 import Learner, summarize
    from supermimic_mlx.optim import flat

    mx.random.seed(0)
    prior = CodePrior(obs_dim=7, d_model=16, ff=32, layers=1, heads=2, dropout=0.0)
    lrn = Learner(prior, lr=1e-3)
    r = np.random.default_rng(0)
    x = r.normal(size=(64, 7)).astype(np.float32)
    y = r.integers(0, 2401, (64, 4)).astype(np.int32)
    lrn.train_pass(x[:32], y[:32], np.random.default_rng(1), 32)  # one good update: moments and step are nonzero
    snap = lambda: ({k: np.array(v) for k, v in flat(prior.parameters()).items()},  # noqa: E731
                    {k: np.array(v) for k, v in flat(lrn.opt.state).items()})  # fmt: skip
    p0, o0 = snap()
    mean0, var0, upd0 = prior.obs_norm.mean.copy(), prior.obs_norm.var.copy(), prior.obs_norm.updates
    bad = x.copy()
    bad[3, 2] = np.nan
    table = lrn.train_pass(bad, y, np.random.default_rng(2), 64)  # one minibatch holding a NaN observation
    assert table.shape == (1, 8) and table[0, 3] == 1.0
    p1, o1 = snap()
    assert all(np.array_equal(p0[k], p1[k]) for k in p0) and all(np.array_equal(o0[k], o1[k]) for k in o0)
    assert np.array_equal(prior.obs_norm.mean, mean0) and np.array_equal(prior.obs_norm.var, var0)
    assert prior.obs_norm.updates == upd0  # the poisoned statistics are not taken either
    good = lrn.train_pass(x, y, np.random.default_rng(3), 64)  # and training carries on, finite
    assert good[0, 3] == 0.0 and np.isfinite(good[0, :3]).all()
    p2, _ = snap()
    assert any(not np.array_equal(p1[k], p2[k]) for k in p1)
    s = summarize(np.concatenate((table, good)), 100.0)
    assert s["nonfinite"] == 1.0 and math.isfinite(s["loss"]) and math.isfinite(s["grad_norm"])  # of the good rows


def test_a_teacher_array_of_the_wrong_shape_is_a_clear_error(teacher):
    from supermimic_mlx.gpc.stage2 import Teacher, load_teacher
    from supermimic_mlx.kinematics import Kinematics
    from supermimic_mlx.motion import MotionLib
    from supermimic_mlx.robots import g1
    from supermimic_mlx.sim import XiLayout

    _, ck, _ = load_teacher(str(teacher))
    key = next(k for k, v in ck["pi"].items() if v.ndim == 2 and not k.startswith(("obs_norm", "goal_norm")))
    ck["pi"][key] = ck["pi"][key][:-1]
    kin = Kinematics()
    motion = MotionLib.from_dir(g1.MOTION_DIR, kin, g1.load_motion)
    with pytest.raises(SystemExit, match="Expected shape"):
        Teacher(ck, motion, kin, XiLayout())


@pytest.fixture(scope="module")
def own_run(teacher, tmp_path_factory):
    """A tiny run on its own copy of the teacher checkpoint (so that the test may delete the original)."""
    base = tmp_path_factory.mktemp("own")
    orig, d = base / "teacher", base / "prior"
    orig.mkdir()
    for ext in (".safetensors", ".json"):
        shutil.copy(teacher / f"{TEACHER_CKPT}{ext}", orig / f"{TEACHER_CKPT}{ext}")
    _stage2("--teacher", str(orig), *TINY, "--log_dir", str(d))
    return orig, d


def test_the_teacher_is_pinned_in_the_run_directory_and_resume_survives_losing_the_original(own_run, tmp_path):
    orig, d = own_run
    pinned = d / "teacher"
    for ext in (".safetensors", ".json"):
        f = pinned / f"{TEACHER_CKPT}{ext}"
        assert f.exists() and not f.is_symlink()
        assert f.read_bytes() == (orig / f"{TEACHER_CKPT}{ext}").read_bytes()
    t = json.loads((d / "ckpt_000002.json").read_text())["teacher"]
    assert t["path"] == str((orig / TEACHER_CKPT).resolve()) and t["pinned"] == str((pinned / TEACHER_CKPT).resolve())
    gone = orig.with_name("teacher_gone")
    orig.rename(gone)
    try:
        _stage2("--resume", str(d), *TINY, "--log_dir", str(tmp_path))  # the original is missing: the pinned copy
        a, b = _load(d / "ckpt_000002"), _load(tmp_path / "ckpt_000002")
        assert all(np.array_equal(np.array(v), np.array(b["prior"][k])) for k, v in a["prior"].items())
        mb = b["meta"]["teacher"]
        assert mb["sha256"] == t["sha256"] and mb["path"] == t["path"]  # the original path is kept in the meta
        assert (tmp_path / "teacher" / f"{TEACHER_CKPT}.safetensors").exists()  # pinned in the new log dir too
        (pinned / f"{TEACHER_CKPT}.safetensors").write_bytes(b"corrupt")
        bad = _stage2("--resume", str(d), *TINY, "--log_dir", str(tmp_path / "bad"), ok=False)
        assert bad.returncode != 0  # the sha256 check applies to the pinned copy too
    finally:
        gone.rename(orig)
        shutil.copy(orig / f"{TEACHER_CKPT}.safetensors", pinned / f"{TEACHER_CKPT}.safetensors")


def test_resume_falls_back_to_the_original_teacher_when_no_pinned_copy_exists(own_run, tmp_path):
    orig, d = own_run
    old = tmp_path / "old"
    shutil.copytree(d, old, ignore=shutil.ignore_patterns("teacher"))
    meta = json.loads((old / "ckpt_000002.json").read_text())
    meta["teacher"].pop("pinned")
    (old / "ckpt_000002.json").write_text(json.dumps(meta))
    _stage2("--resume", str(old), *TINY, "--log_dir", str(tmp_path / "out"))
    assert (tmp_path / "out" / "ckpt_000002.safetensors").exists()


def test_resume_refuses_another_corpus(own_run, tmp_path):
    orig, d = own_run
    meta = json.loads((d / "ckpt_000002.json").read_text())
    fp = meta["corpus_fp"]
    assert len(fp) == 12
    other = tmp_path / "other"
    shutil.copytree(d, other)
    meta["corpus_fp"] = "0" * 12
    (other / "ckpt_000002.json").write_text(json.dumps(meta))
    done = _stage2("--resume", str(other), *TINY, "--log_dir", str(tmp_path / "out"), ok=False)
    assert done.returncode != 0 and "0" * 12 in done.stderr and fp in done.stderr, done.stderr[-2000:]
    assert not list(tmp_path.glob("out/ckpt_*"))


def test_corpus_fingerprint_is_the_sorted_names_with_frame_counts():
    from supermimic_mlx.gpc.stage2 import corpus_fingerprint

    class Lib:
        names = ["b", "a"]
        clip_len_np = np.array([10, 20])

    want = hashlib.sha256(json.dumps([["a", 20], ["b", 10]]).encode()).hexdigest()[:12]
    assert corpus_fingerprint(Lib) == want
    Lib.clip_len_np = np.array([10, 21])
    assert corpus_fingerprint(Lib) != want


def test_resume_into_the_same_log_dir_drops_rows_past_the_restored_iteration(own_run, tmp_path):
    orig, d = own_run
    run = tmp_path / "run"
    shutil.copytree(d, run)
    with open(run / "train_log.csv", "a") as f:  # rows of iterations the checkpoint does not contain (a crash)
        f.write(open(run / "train_log.csv").read().splitlines()[-1].replace("2,", "3,", 1) + "\n")
    assert [int(r["iteration"]) for r in csv.DictReader(open(run / "train_log.csv"))] == [1, 2, 3]
    _stage2("--resume", str(run), "--log_dir", str(run), *TINY, "--iterations", "3")
    assert [int(r["iteration"]) for r in csv.DictReader(open(run / "train_log.csv"))] == [1, 2, 3]
    rows = list(csv.DictReader(open(run / "train_log.csv")))
    assert int(rows[-1]["examples"]) == 3 * 256
