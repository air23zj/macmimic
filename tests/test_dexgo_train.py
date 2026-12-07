"""DexGO in the hand trainer (supermimic_mlx.dex.train --task dexgo): a short run on tiny networks in each loop (actor |
learner and sequential) exits cleanly with a checkpoint that carries its training wall time, the curriculum's state
and the optimizers' states, DexGO's log columns and no evaluation; a run resumes in its own directory (--init_parts all)
with its clock, iteration count, simulator steps, learner, optimizers and curriculum going on, and a non-empty
directory is refused otherwise; the replay of the preset's 1,024 worlds fits in memory; an invalid record reaches the
replay only with finite values, and the normalizers see only the valid rows; the logged episode length leaves unstable
episodes out. The preset and option parsing is tested in test_dex_presets.py.

Each run is a subprocess: the trainer sets process-wide MLX precision switches."""

import csv
import dataclasses
import json
import math
import os
import subprocess
import sys
import time
import types

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.checkpoint import load_tree, save_tree
from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.dexgo import sim as S
from supermimic_mlx.dex.dexgo.curriculum import Curriculum
from supermimic_mlx.dex.dexgo.goals import TASKS
from supermimic_mlx.dex.dexgo.learner import PLACEHOLDER_STATE
from supermimic_mlx.dex.dexgo.objects import train_objects
from supermimic_mlx.dex.train import (
    OPTIMIZERS,
    PRESETS,
    episode_lengths,
    parse,
    restore_curriculum,
    sanitize_record,
    trim_csv,
    valid_rows,
)
from tests.dexgo_helpers import grid_library, write_library
from tests.test_dex_pen_train import ROOT, TINY, _run

DEXGO_COLS = ["goals_per_world_min", "drops_per_world_min", "ep_len", "tasks_learned"]
# the last columns: the unstable worlds, the non-finite rows, then the unstable worlds by cause (M1)
HEALTH_COLS = ["unstable", "nonfinite_rows", "unstable_nonfinite", "unstable_far", "unstable_fast", "unstable_clock",
               "unstable_warning"]  # fmt: skip
# after them (ruling P3-i): the logged iteration's policy-update diagnostics, then the tasks whose level changed
DIAG_COLS = ["pi_gradnorm", "imag_kernel", "imag_cover", "imag_reg", "imag_drop", "imag_boot", "imag_pfail", "v_start",
             "width_changes"]  # fmt: skip
PARTS = ["imag_kernel", "imag_cover", "imag_reg", "imag_drop", "imag_boot"]  # the imagined objective's parts


def _library(tmp_path) -> tuple[str, ...]:
    """A grid library of 2 training objects and the trainer's arguments for it."""
    objs = train_objects()[:2]
    write_library(tmp_path / "grasps", "train", grid_library(objs))
    return "--task", "dexgo", *TINY, "--num_objects", "2", "--grasp_library", str(tmp_path / "grasps")


@pytest.mark.parametrize("extra", [[], ["--no-overlap"]], ids=["dexgo_macmimic", "dexgo_macmimic --no-overlap"])
def test_dexgo_smoke_run(tmp_path, extra):
    """64 worlds, 6 iterations, tiny networks, on a grid library of 2 training objects, in each loop: the run exits
    cleanly; ckpt_000006 (the averaged actor) and last.* carry the training wall time, the simulator steps and the
    curriculum's state; checkpoints.csv has its row; train_log.csv has DexGO's columns; nothing is evaluated. The log's
    last columns (ruling P3-i) are the policy update's diagnostics, NaN before the first policy update like pi_loss, then
    finite, the objective's parts summing to minus pi_loss (to the log's 6 significant digits), and no width changes."""
    d = str(tmp_path / "run")
    _run(d, *_library(tmp_path), *extra)
    args = json.load(open(os.path.join(d, "args.json")))
    assert (args["task"], args["preset"], args["overlap"]) == ("dexgo", "dexgo_macmimic", not extra)
    steps = 16 + 2 + 3 + 2 + 3 + 2 + 3  # the warm-up, then 2.5 steps per iteration
    for f in ("ckpt_000006.safetensors", "ckpt_000006.json", "last.safetensors", "last.json", "done"):
        assert os.path.exists(os.path.join(d, f)), f
    meta = json.load(open(os.path.join(d, "ckpt_000006.json")))
    assert meta["iteration"] == 6 and meta["wall_time"] > 0 and meta["sim_steps"] == steps * 64
    assert meta["args"]["task"] == "dexgo" and meta["saved_at"]
    # ruling P3-m: the preset's wrist tracking, recorded where the evaluation reads it
    assert args["wrist_track"] == meta["args"]["wrist_track"] == PRESETS["dexgo_macmimic"]["wrist_track"]
    # ruling P3-p: the preset's wrist translation step, recorded likewise
    assert args["wrist_pos_step"] == meta["args"]["wrist_pos_step"] == PRESETS["dexgo_macmimic"]["wrist_pos_step"]
    assert args["torque_weight"] == meta["args"]["torque_weight"] == 0.01  # ruling P3-t: the paper's, recorded
    assert args["drop_penalty"] == meta["args"]["drop_penalty"] == -30.0  # ruling P3-u: the paper's, recorded
    Curriculum().load_state_dict(meta["curriculum"])
    assert json.load(open(os.path.join(d, "last.json"))) == meta
    rows = list(csv.DictReader(open(os.path.join(d, "checkpoints.csv"))))
    assert len(rows) == 1
    r = rows[0]
    assert int(r["iteration"]) == 6 and int(r["sim_steps"]) == steps * 64
    assert float(r["train_wall_h"]) == pytest.approx(meta["wall_time"] / 3600, abs=1e-4)
    assert (int(r["tasks_unlocked"]), int(r["tasks_learned"])) == (4, 0)  # R, T, G, L; nothing learned in 6 iterations
    assert r["widths"].split() == [f"{t}:10" for t in TASKS]
    log = list(csv.DictReader(open(os.path.join(d, "train_log.csv"))))
    assert list(log[0])[10:14] == DEXGO_COLS
    assert [int(r["iteration"]) for r in log] == [1, 3, 6]
    for k in ("wm_loss", "fail_loss", "wm_holdout", "pi_loss", "v_loss", "goals_per_world_min", "drops_per_world_min",
              "tasks_learned", "it_per_s", *HEALTH_COLS):  # fmt: skip
        assert math.isfinite(float(log[-1][k])), k
    assert list(log[0])[-16:-9] == HEALTH_COLS and list(log[0])[-9:] == DIAG_COLS
    assert all(math.isnan(float(log[0][k])) for k in DIAG_COLS[:-1])  # iteration 0 has no policy update (wm only)
    for r in log[1:]:
        assert all(math.isfinite(float(r[k])) for k in DIAG_COLS), r
        parts, pi_loss = [float(r[k]) for k in PARTS], float(r["pi_loss"])
        assert abs(sum(parts) + pi_loss) <= 1e-5 * (abs(pi_loss) + sum(map(abs, parts))), (parts, pi_loss)
        assert float(r["pi_gradnorm"]) > 0 and 0 < float(r["imag_pfail"]) <= 0.1  # the preset's failure_clip
    assert [int(r["width_changes"]) for r in log] == [0, 0, 0]
    for r in log:  # each unstable world counts under at least one cause
        assert sum(int(r[k]) for k in HEALTH_COLS[2:]) >= int(r["unstable"]) >= 0
    assert not any(f.startswith("eval") or f.endswith("_eval.json") for f in os.listdir(d))
    t = load_tree(os.path.join(d, "last"))
    w = t["pi"]
    assert np.asarray(w["net.layers.0.weight"]).shape[1] == 141 and np.asarray(w["net.layers.3.weight"]).shape[0] == 26
    assert "pi_live" in t  # the preset's policy average: ckpt_* holds it, last.* both
    assert set(OPTIMIZERS) <= set(t)  # last.* keeps the optimizers' states (--init_parts all)
    assert float(t["opt_wm"]["t"]) == 6 * 2 and float(t["opt_pi"]["t"]) == 5  # 2 world-model updates per iteration;
    # the policy's from iteration 1 (--wm_only_iters 1)
    assert float(np.asarray(w["norm.count"])) == steps * 64
    counts = {float(np.asarray(t[m][k])) for m in ("wm", "fail") for k in t[m] if k.endswith("count")}
    assert len(counts) == 1 and 0 < counts.pop() <= steps * (64 - 6)  # the training worlds' valid rows, once each


def test_dexgo_replay_bytes():
    """The preset's replay (1,024 worlds x 1,000 steps of the task environment's record: per-step context, memory and
    observation) stays under 3 GB; computed from the fields, nothing allocated."""
    a = parse(["--preset", "dexgo_macmimic"])
    objs = train_objects()[:1]
    f = S.DexGoTaskEnv(2, objs, grid_library(objs), nthread=1).replay_fields()
    assert f["xi"] == ((12,), np.float32) and f["m"] == ((164,), np.float32) and f["hist"] == ((141,), np.float32)
    per_step = sum(math.prod(s) * np.dtype(dt).itemsize for s, dt in f.values())
    assert (a.num_envs, a.buffer_steps) == (1024, 1000)
    assert per_step * a.num_envs * a.buffer_steps < 3e9, per_step * a.num_envs * a.buffer_steps / 1e9


def _fields() -> dict:
    """DexGoTaskEnv.replay_fields() without an environment (it reads nothing of one)."""
    return S.DexGoTaskEnv.replay_fields(None)


def test_invalid_rows_reach_the_replay_finite():
    """Every float field of an invalid record row is made finite before the replay (the learner's masks multiply, so one
    NaN in a masked step would poison an update): a non-finite x1 becomes x, a non-finite x the learner's placeholder
    state (and x1 with it), any other non-finite value 0; valid stays False. A row the environment called valid that
    holds a non-finite value is made invalid too. Valid rows and the caller's record are left as they were."""
    f, N, rng = _fields(), 5, np.random.default_rng(0)
    rec = {k: (rng.random((N, *s)) < 0.5 if dt == np.bool_ else rng.normal(size=(N, *s))).astype(dt)
           for k, (s, dt) in f.items()}  # fmt: skip
    rec["valid"][:] = [True, False, False, True, False]
    floats = [k for k, (_, dt) in f.items() if dt != np.bool_]
    assert set(floats) == {"x", "x1", "u", "action", "m", "hist", "contact", "pulse", "xi", "reward"}
    for k in floats:
        rows = rec[k].reshape(N, -1)  # a view
        rows[1] = np.nan  # row 1: every float field but x non-finite (all but a first 0.5; x1 all of it)
        if k not in ("x", "x1"):
            rows[1, 0] = 0.5
        rows[2] = np.inf if k == "x" else np.nan  # row 2: x too
        rows[3, -1] = np.nan  # row 3: called valid, but holds a NaN in every field
    rec["x"][1] = rng.normal(size=rec["x"].shape[1])
    before = {k: v.copy() for k, v in rec.items()}
    out, n = sanitize_record(rec)
    assert n == 1  # row 3: the environment called it valid
    for k, v in rec.items():
        np.testing.assert_array_equal(v, before[k], err_msg=k)  # the caller's record untouched
    buf = DexReplay(2, N, f)
    buf.add(out)
    for k in floats:
        assert np.isfinite(buf.data[k][0]).all(), k
        for row in (0, 4):  # valid, and invalid but finite: unchanged
            np.testing.assert_array_equal(buf.data[k][0, row], before[k][row].astype(f[k][1]), err_msg=k)
    assert buf.data["valid"][0].tolist() == [True, False, False, False, False]
    np.testing.assert_array_equal(buf.data["x1"][0, 1], before["x"][1])
    np.testing.assert_array_equal(buf.data["x"][0, 2], PLACEHOLDER_STATE)
    np.testing.assert_array_equal(buf.data["x1"][0, 2], PLACEHOLDER_STATE)
    assert buf.data["u"][0, 1, 0] == 0.5 and (buf.data["u"][0, 1, 1:] == 0).all()
    assert buf.data["reward"][0, 1] == 0.5 and buf.data["reward"][0, 2] == 0.0
    for k in ("terminated", "done"):
        np.testing.assert_array_equal(buf.data[k][0], before[k])
    again, n = sanitize_record(out)
    assert again is out and n == 0  # nothing to do: the same record
    np.testing.assert_array_equal(valid_rows(out, np.array([0, 2, 3, 4])), [0])
    np.testing.assert_array_equal(valid_rows(out, np.arange(1, 5)), [])


def test_nonfinite_memory_in_a_valid_row_is_counted():
    """A row the environment called valid with a NaN in its memory alone: made invalid, its memory finite, the rest of
    it as it was, and counted (the trainer's nonfinite_rows); an invalid row's NaN is not counted."""
    f, N, rng = _fields(), 3, np.random.default_rng(1)
    rec = {k: (np.ones((N, *s), bool) if dt == np.bool_ else rng.normal(size=(N, *s))).astype(dt) for k, (s, dt) in f.items()}
    rec["m"][1, 7] = np.nan
    rec["valid"][2] = False
    rec["m"][2, 0] = np.nan
    out, n = sanitize_record(rec)
    assert n == 1 and out["valid"].tolist() == [True, False, False]
    assert np.isfinite(out["m"]).all() and out["m"][1, 7] == 0.0
    np.testing.assert_array_equal(np.delete(out["m"][1], 7), np.delete(rec["m"][1], 7))
    for k in f:
        if k not in ("m", "valid"):
            assert out[k] is rec[k], k


def test_restore_curriculum_from_a_checkpoint():
    """--init_from ... --init_parts curriculum: the environment's curriculum continues from the checkpoint's state."""
    src = Curriculum()
    for _ in range(401):
        src.report(0, 0, True, True)
    env = types.SimpleNamespace(curriculum=Curriculum())
    restore_curriculum(env, {"meta": {"curriculum": src.state_dict()}})
    assert env.curriculum.state_dict() == src.state_dict() and env.curriculum.level[0] == 1
    with pytest.raises(ValueError, match="curriculum"):
        restore_curriculum(env, {"meta": {}})


def _fails(log_dir: str, *argv: str) -> str:
    """The trainer's stderr when it exits with an error (it must)."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-m", "supermimic_mlx.dex.train", *argv, "--log_dir", log_dir], env=env, cwd=ROOT,
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode != 0, r.stdout[-2000:]
    return r.stderr


def _run_out(log_dir: str, *argv: str) -> str:
    """The trainer's stdout (it must exit cleanly)."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-m", "supermimic_mlx.dex.train", *argv, "--log_dir", log_dir], env=env, cwd=ROOT,
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    return r.stdout


def test_dexgo_resume_in_place(tmp_path):
    """Ruling I3: a run stopped at iteration 3 (--stop_after: a crash after its checkpoint) resumes in its own directory
    with --init_from DIR --init_parts all and ends at 6: the clock goes on from the checkpoint's wall_time, as do the
    iteration count, the simulator steps, the normalizers (the actor's count), the optimizers (their step counts) and
    the curriculum's windows; the meta records resumed_from; train_log.csv and checkpoints.csv hold each iteration's
    rows once; the first run's args.json stays. (The checkpoint's wall_time is moved an hour on before the resume, so
    the resumed clock's origin shows.) Ruling M2: the directory, now not empty, is refused to a run that does not
    resume it, and to a resume from another run's checkpoint. Ruling P3-h: the resume switches the wide goal kernel on
    (--goal_kernel_wide 4, the first run had the paper's reward): accepted, given to the simulator and imagination
    alike, recorded in args_resumed_*.json and the new checkpoints' meta (args.json keeps the first run's 0). Ruling
    P3-m: the first run tracks the wrist with a ramp that is not the preset's (--wrist_track); the resume, without the
    flag, keeps the run's tracking, not the preset's default, and records it."""
    argv = _library(tmp_path)
    d = str(tmp_path / "run")
    track = next(t for t in ("ramp3", "ramp2") if t != PRESETS["dexgo_macmimic"]["wrist_track"])
    _run(d, *argv, "--stop_after", "3", "--wrist_track", track, "--wrist_pos_step", "0.02",
         "--torque_weight", "0.0025", "--drop_penalty", "-90")
    first = load_tree(os.path.join(d, "last"))
    m1, steps1 = first["meta"], 16 + 2 + 3 + 2  # the warm-up, then iterations 0-2 (2.5 steps each)
    assert m1["iteration"] == 3 and m1["sim_steps"] == steps1 * 64 and "resumed_from" not in m1
    args1 = open(os.path.join(d, "args.json")).read()
    assert "is not empty" in _fails(d, *argv)  # a fresh run into it
    assert "is not empty" in _fails(d, *argv, "--init_from", str(tmp_path / "other"), "--init_parts", "all")
    wall0 = m1["wall_time"] + 3600.0
    assert m1["args"]["wrist_track"] == json.loads(args1)["wrist_track"] == track
    assert m1["args"]["wrist_pos_step"] == json.loads(args1)["wrist_pos_step"] == 0.02  # not the preset's 0.015
    assert m1["args"]["torque_weight"] == json.loads(args1)["torque_weight"] == 0.0025
    assert m1["args"]["drop_penalty"] == json.loads(args1)["drop_penalty"] == -90.0
    json.dump(m1 | {"wall_time": wall0}, open(os.path.join(d, "last.json"), "w"))

    t0 = time.time()
    out = _run_out(d, *argv, "--init_from", d, "--init_parts", "all", "--goal_kernel_wide", "4")
    elapsed = time.time() - t0
    assert "wide goal kernel W = 4 beside the paper's (simulator 4, imagination 4;" in out, out[-2000:]
    assert f"wrist tracking {track} (--wrist_track" in out, out[-2000:]
    assert "translation step 0.02 m (--wrist_pos_step" in out, out[-2000:]  # the resume kept the run's, not 0.015
    assert "torque weight 0.0025 (simulator 0.0025, imagination 0.0025; --torque_weight" in out, out[-2000:]
    assert "drop penalty -90 (simulator -90, imagination -90; --drop_penalty" in out, out[-2000:]
    t = load_tree(os.path.join(d, "last"))
    m = t["meta"]
    assert m["iteration"] == 6 and m["sim_steps"] == 2 * steps1 * 64
    assert 0 < m["wall_time"] - wall0 < elapsed  # the clock went on from the checkpoint's
    assert m["resumed_from"] == [{"checkpoint": os.path.abspath(os.path.join(d, "last")), "iteration": 3,
                                  "wall_time": wall0, "sim_steps": steps1 * 64,
                                  "at": m["resumed_from"][0]["at"]}]  # fmt: skip
    assert json.load(open(os.path.join(d, "ckpt_000006.json")))["resumed_from"] == m["resumed_from"]
    for k in ("pi", "pi_live"):  # the live actor's normalizer and the average's (which copies it) went on
        assert float(np.asarray(t[k]["norm.count"])) == 2 * steps1 * 64, k
    assert float(t["opt_wm"]["t"]) == 6 * 2 and float(t["opt_pi"]["t"]) == 5  # fresh optimizers would show 6 and 3
    for k in ("wm", "fail", "critic"):
        c0, c1 = (float(np.asarray(tr[k]["norm.count"])) for tr in (first, t))
        assert c1 > c0 > 0, k
    for k in ("tol", "win"):  # the curriculum's windows went on (they only grow below 400 outcomes)
        assert all(len(b) >= len(a) for a, b in zip(m1["curriculum"][k], m["curriculum"][k])), k
    assert sum(map(len, m["curriculum"]["tol"])) > sum(map(len, m1["curriculum"]["tol"]))
    log = list(csv.DictReader(open(os.path.join(d, "train_log.csv"))))
    assert [int(r["iteration"]) for r in log] == [1, 3, 4, 6]
    assert float(log[2]["wall_h"]) > wall0 / 3600 and int(log[2]["sim_steps"]) > int(log[1]["sim_steps"])
    rows = list(csv.DictReader(open(os.path.join(d, "checkpoints.csv"))))
    assert [int(r["iteration"]) for r in rows] == [3, 6]
    assert float(rows[1]["train_wall_h"]) == pytest.approx(m["wall_time"] / 3600, abs=1e-4)
    assert open(os.path.join(d, "args.json")).read() == args1
    assert json.loads(args1)["goal_kernel_wide"] == 0.0 and m1["args"]["goal_kernel_wide"] == 0.0
    resumed_args = [f for f in os.listdir(d) if f.startswith("args_resumed_")]
    assert len(resumed_args) == 1
    ra = json.load(open(os.path.join(d, resumed_args[0])))
    assert (ra["init_parts"], ra["goal_kernel_wide"], ra["wrist_track"]) == ("all", 4.0, track)
    assert ra["wrist_pos_step"] == m["args"]["wrist_pos_step"] == 0.02
    assert ra["torque_weight"] == m["args"]["torque_weight"] == 0.0025
    assert ra["drop_penalty"] == m["args"]["drop_penalty"] == -90.0
    assert m["args"]["goal_kernel_wide"] == 4.0 and m["args"]["wrist_track"] == track
    assert "is not empty" in _fails(d, *argv, "--init_from", os.path.join(d, "last"), "--init_parts", "wm")


def test_trim_csv(tmp_path):
    """A resume in place keeps a log's complete rows up to the resumed iteration (a crashed run's later rows and a
    half-written last line go); a log with other columns is refused."""
    path = str(tmp_path / "log.csv")
    open(path, "w").write("iteration,a,b\n1,0.5,x\n3,0.25,y\n5,0.1,z\n6,0.0")
    trim_csv(path, 3, "iteration,a,b\n")
    assert open(path).read() == "iteration,a,b\n1,0.5,x\n3,0.25,y\n"
    trim_csv(str(tmp_path / "missing.csv"), 3, "iteration\n")  # nothing to trim
    with pytest.raises(SystemExit, match="columns"):
        trim_csv(path, 3, "iteration,a\n")


def test_episode_lengths_leave_unstable_episodes_out():
    """T8: DexGO's logged episode length counts the episodes that ended by a drop or a time-out, not those that ended
    because the simulation broke; the other tasks' info has no such flag and keeps every episode."""
    info = {"episode_len": np.array([600, 12, 37, 5]), "episode_unstable": np.array([False, True, False, True])}
    assert episode_lengths(info, True) == [600, 37]
    assert episode_lengths({"episode_len": np.array([3, 4])}, False) == [3, 4]


def _assert_same_tree(a: dict, b: dict) -> None:
    """Two load_tree dicts hold the same meta and the same arrays, bit for bit."""
    from mlx.utils import tree_flatten

    assert a["meta"] == b["meta"]
    fa, fb = (dict(tree_flatten({k: v for k, v in t.items() if k != "meta"})) for t in (a, b))
    assert fa.keys() == fb.keys()
    for k in fa:
        np.testing.assert_array_equal(np.array(fa[k]), np.array(fb[k]), err_msg=k)


def test_dexgo_keep_full_states_and_replay(tmp_path):
    """Ruling P3-i: with --keep_full_states every checkpoint also keeps the full state as state_NNNNNN.* (here at 3 and
    6, --ckpt_every 3); the last one is last.* bit for bit. A replay resumes from state_000003 into a new directory
    (ruling M2 allows a fresh empty one) and continues at iteration 3: its log starts at 4, its meta records
    resumed_from, its iteration count, simulator steps and optimizer step counts go on from the kept state's, it keeps
    no states of its own without the flag, and the source run is left as it was. Resuming a kept state in place is
    refused (it would cut the run's logs back to it). width_changes counts the tasks whose curriculum level changed
    since the previous line: a replay from a copy of state_000003 whose unlocked tasks each hold 399 successes at their
    width moves up every task that reports a goal, and its lines' counts add up to the levels that changed."""
    argv = _library(tmp_path)
    d, d2, d3 = (str(tmp_path / n) for n in ("run", "replay", "replay_up"))
    _run(d, *argv, "--keep_full_states", "--ckpt_every", "3")
    for it in (3, 6):
        for f in (f"state_{it:06d}.safetensors", f"state_{it:06d}.json", f"ckpt_{it:06d}.safetensors"):
            assert os.path.exists(os.path.join(d, f)), f
    _assert_same_tree(load_tree(os.path.join(d, "state_000006")), load_tree(os.path.join(d, "last")))
    kept = load_tree(os.path.join(d, "state_000003"))
    steps1 = 16 + 2 + 3 + 2  # the warm-up, then iterations 0-2 (2.5 steps each)
    assert kept["meta"]["iteration"] == 3 and kept["meta"]["sim_steps"] == steps1 * 64
    assert {"pi", "pi_live", "wm", "fail", "critic", *OPTIMIZERS} <= set(kept)
    before = {f: open(os.path.join(d, f), "rb").read() for f in os.listdir(d)}

    src = os.path.join(d, "state_000003")
    _run(d2, *argv, "--init_from", src, "--init_parts", "all")
    assert {f: open(os.path.join(d, f), "rb").read() for f in os.listdir(d)} == before  # the source run untouched
    t = load_tree(os.path.join(d2, "last"))
    m = t["meta"]
    assert m["iteration"] == 6 and m["sim_steps"] == 2 * steps1 * 64
    assert m["resumed_from"] == [{"checkpoint": os.path.abspath(src), "iteration": 3, "sim_steps": steps1 * 64,
                                  "wall_time": kept["meta"]["wall_time"], "at": m["resumed_from"][0]["at"]}]  # fmt: skip
    assert float(t["opt_wm"]["t"]) == 6 * 2 and float(t["opt_pi"]["t"]) == 5  # fresh optimizers would show 6 and 3
    assert [int(r["iteration"]) for r in csv.DictReader(open(os.path.join(d2, "train_log.csv")))] == [4, 6]
    assert [int(r["iteration"]) for r in csv.DictReader(open(os.path.join(d2, "checkpoints.csv")))] == [6]
    assert os.path.exists(os.path.join(d2, "args.json")) and not any(f.startswith("state_") for f in os.listdir(d2))
    assert "kept state" in _fails(d, *argv, "--init_from", src, "--init_parts", "all")

    up = load_tree(os.path.join(d, "state_000003"))  # a copy whose unlocked tasks are one goal from moving up
    cur = up["meta"]["curriculum"]
    cur["win"] = [[1] * 399 if u else w for u, w in zip(cur["unlocked"], cur["win"])]
    (tmp_path / "up").mkdir()
    save_tree(str(tmp_path / "up" / "state_000003"), up)
    _run(d3, *argv, "--init_from", str(tmp_path / "up" / "state_000003"), "--init_parts", "all")
    end = load_tree(os.path.join(d3, "last"))["meta"]["curriculum"]
    moved = sum(a != b for a, b in zip(cur["level"], end["level"]))
    rows = list(csv.DictReader(open(os.path.join(d3, "train_log.csv"))))
    assert moved >= 1 and sum(int(r["width_changes"]) for r in rows) == moved, (moved, rows)


def test_resume_restores_the_learner_state(tmp_path):
    """resume_dexgo on _save_dexgo's last.*: a fresh learner (another seed) gets every network parameter (normalizers
    included) and every optimizer state array (step counts, Adam moments, Muon buffers) of the saved one bit for bit,
    and the curriculum's state, from which the environment's episodes restart (their tasks, widths and levels); a
    checkpoint without optimizer states, or of other network sizes, is refused. With --keep_full_states the checkpoint
    also keeps state_NNNNNN.*, the same arrays and meta as last.*."""
    from mlx.utils import tree_flatten, tree_map

    from supermimic_mlx.dex.dexgo.learner import DexGoLearner
    from supermimic_mlx.dex.dexgo.task import XI_DIM
    from supermimic_mlx.dex.learner import LearnerCfg
    from supermimic_mlx.dex.train import _save_dexgo, resume_dexgo

    objs = train_objects()[:1]
    env = S.DexGoTaskEnv(2, objs, grid_library(objs), nthread=1)
    cfg = LearnerCfg(wm_hidden=(32, 32), critic_hidden=(32, 32), wm_opt="muon")
    L = DexGoLearner(env.task, XI_DIM, cfg, seed=0)
    rng = np.random.default_rng(0)
    rand = lambda v: mx.array(rng.normal(size=v.shape).astype(np.float32))  # noqa: E731
    mods = lambda lrn: (lrn.actor, lrn.wm, lrn.fail, lrn.critic)  # noqa: E731
    for mod in mods(L):  # every parameter random, the normalizers' included
        mod.update(tree_map(rand, mod.parameters()))
    for o in OPTIMIZERS:  # every optimizer array, in place (the compiled updates hold the optimizers' dicts)
        st = getattr(L, o).state
        st["t"] = mx.array(7.0)
        for g in ("m", "v", "buf"):
            for k in st[g]:
                st[g][k] = rand(st[g][k])
    assert L.opt_wm.state["buf"] and L.opt_wm.state["m"]  # Muon buffers and Adam moments both present
    for _ in range(401):  # T one level up (width 8); R, G and L at p = 1 (weight 0), so every draw is T
        env.curriculum.report(1, 0, True, False)
        for task in (0, 2, 3):
            env.curriculum.report(task, 0, False, True)
    args = types.SimpleNamespace(log_dir=str(tmp_path), num_envs=2, task="dexgo", keep_full_states=True)
    _save_dexgo(args, L, env, 7, 123.5)
    path = os.path.join(str(tmp_path), "last")
    saved = load_tree(path)
    _assert_same_tree(load_tree(os.path.join(str(tmp_path), "state_000007")), saved)  # --keep_full_states: last.*'s

    env2 = S.DexGoTaskEnv(4, objs, grid_library(objs), nthread=1)
    assert (env2._mem_np["sigma"] == 10.0).all()  # its first episodes: the fresh curriculum's
    L2 = DexGoLearner(env2.task, XI_DIM, cfg, seed=1)
    out = resume_dexgo(L2, env2, saved, path)
    assert (out["iteration"], out["wall_time"], out["sim_steps"]) == (7, 123.5, 0)
    assert len(out["resumed_from"]) == 1 and out["resumed_from"][0]["checkpoint"] == os.path.abspath(path)
    trees = lambda lrn: [m.parameters() for m in mods(lrn)] + [getattr(lrn, o).state for o in OPTIMIZERS]  # noqa: E731
    for a, b in zip(trees(L), trees(L2)):
        fa, fb = dict(tree_flatten(a)), dict(tree_flatten(b))
        assert fa.keys() == fb.keys()
        for k in fa:
            np.testing.assert_array_equal(np.array(fa[k]), np.array(fb[k]), err_msg=k)
    assert env2.curriculum.state_dict() == env.curriculum.state_dict() and env2.curriculum.level[1] == 1
    # the episodes restarted from the restored curriculum: every world on T at its width 8 and level 1
    assert (env2.goal_task == 1).all() and (env2.goal_level == 1).all() and (env2._mem_np["sigma"] == 8.0).all()
    assert (env2.age == 0).all() and np.isfinite(np.array(env2.hist)).all()

    with pytest.raises(ValueError, match="optimizer state|missing"):
        resume_dexgo(L2, env2, {k: v for k, v in saved.items() if k != "opt_pi"}, path)
    L3 = DexGoLearner(env2.task, XI_DIM, dataclasses.replace(cfg, wm_hidden=(16, 16)), seed=1)
    with pytest.raises(ValueError, match="wm"):
        resume_dexgo(L3, env2, saved, path)
