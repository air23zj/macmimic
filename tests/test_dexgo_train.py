"""DexGO in the hand trainer (supermimic_mlx.dex.train --task dexgo): a short run on tiny networks in each loop (actor |
learner and sequential) exits cleanly with a checkpoint that carries its training wall time and the curriculum's state,
DexGO's log columns and no evaluation; the replay of the preset's 1,024 worlds fits in memory; an invalid record
reaches the replay only with finite values, and the normalizers see only the valid rows. The preset and option
parsing is tested in test_dex_presets.py.

Each run is a subprocess: the trainer sets process-wide MLX precision switches."""

import csv
import json
import math
import os
import types

import numpy as np
import pytest

from supermimic_mlx.checkpoint import load_tree
from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.dexgo import sim as S
from supermimic_mlx.dex.dexgo.curriculum import Curriculum
from supermimic_mlx.dex.dexgo.goals import TASKS
from supermimic_mlx.dex.dexgo.learner import PLACEHOLDER_STATE
from supermimic_mlx.dex.dexgo.objects import train_objects
from supermimic_mlx.dex.train import parse, restore_curriculum, sanitize_record, valid_rows
from tests.dexgo_helpers import grid_library, write_library
from tests.test_dex_pen_train import TINY, _run

DEXGO_COLS = ["goals_per_world_min", "drops_per_world_min", "ep_len", "tasks_learned"]


@pytest.mark.parametrize("extra", [[], ["--no-overlap"]], ids=["dexgo_macmimic", "dexgo_macmimic --no-overlap"])
def test_dexgo_smoke_run(tmp_path, extra):
    """64 worlds, 6 iterations, tiny networks, on a grid library of 2 training objects, in each loop: the run exits
    cleanly; ckpt_000006 (the averaged actor) and last.* carry the training wall time, the simulator steps and the
    curriculum's state; checkpoints.csv has its row; train_log.csv has DexGO's columns; nothing is evaluated."""
    objs = train_objects()[:2]
    write_library(tmp_path / "grasps", "train", grid_library(objs))
    d = str(tmp_path / "run")
    _run(d, "--task", "dexgo", *TINY, "--num_objects", "2", "--grasp_library", str(tmp_path / "grasps"), *extra)
    args = json.load(open(os.path.join(d, "args.json")))
    assert (args["task"], args["preset"], args["overlap"]) == ("dexgo", "dexgo_macmimic", not extra)
    steps = 16 + 2 + 3 + 2 + 3 + 2 + 3  # the warm-up, then 2.5 steps per iteration
    for f in ("ckpt_000006.safetensors", "ckpt_000006.json", "last.safetensors", "last.json", "done"):
        assert os.path.exists(os.path.join(d, f)), f
    meta = json.load(open(os.path.join(d, "ckpt_000006.json")))
    assert meta["iteration"] == 6 and meta["wall_time"] > 0 and meta["sim_steps"] == steps * 64
    assert meta["args"]["task"] == "dexgo" and meta["saved_at"]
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
              "tasks_learned", "unstable", "nonfinite_rows", "it_per_s"):  # fmt: skip
        assert math.isfinite(float(log[-1][k])), k
    assert list(log[0])[-2:] == ["unstable", "nonfinite_rows"]
    assert not any(f.startswith("eval") or f.endswith("_eval.json") for f in os.listdir(d))
    t = load_tree(os.path.join(d, "last"))
    w = t["pi"]
    assert np.asarray(w["net.layers.0.weight"]).shape[1] == 141 and np.asarray(w["net.layers.3.weight"]).shape[0] == 26
    assert "pi_live" in t  # the preset's policy average: ckpt_* holds it, last.* both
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
