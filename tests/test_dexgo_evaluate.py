"""DexGO's evaluation (supermimic_mlx.dex.dexgo.evaluate): seeded episode specs per (object, goal type), an infeasible
pair skipped and listed (ruling T5-a); per-spec outcomes independent of the batch; every spec finishing exactly once
within the episode limit; Table 1's layout; the --all mode's csv over a run's checkpoints. Grid helper libraries (no
data/ reads), at most 16 worlds on one thread."""

import csv
import functools
import json
from collections import Counter

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx import nprot
from supermimic_mlx.checkpoint import save_tree
from supermimic_mlx.dex.dexgo import evaluate as EV
from supermimic_mlx.dex.dexgo import goals as GO
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo import sim as S
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects
from supermimic_mlx.dex.networks import Actor
from supermimic_mlx.optim import flat
from tests.dexgo_helpers import grid_library, write_library

OBJ = _test_objects()[:2]
CENTRE = np.array(sc.WORKSPACE_CENTRE)
G_TYPES = [t for t in GO.EVAL_TYPES if "G" in t]


@functools.lru_cache(maxsize=1)
def _lib():
    return grid_library(OBJ)


def _sampler(lib=None) -> GO.GoalSampler:
    return GO.GoalSampler(_lib() if lib is None else lib, OBJ)


def _key(s: GO.EpisodeSpec) -> tuple:
    return (s.obj, s.task, s.start, s.target, *np.round(s.wrist_quat, 12), *np.round(s.G_p, 12),
            *np.round(s.G_R, 12).ravel())  # fmt: skip


def _env(n, max_steps) -> S.DexGoTaskEnv:
    return S.DexGoTaskEnv(n, OBJ, _lib(), mode="eval", nthread=1, max_steps=max_steps)


def _rowwise_actor():
    """A fixed NumPy policy whose row i depends only on observation row i (no BLAS: its blocking may depend on the
    batch size); float64, tanh-squashed, large enough to move the hand."""
    W = np.random.default_rng(0).normal(size=(141, 26)) * 0.3

    def act(obs):
        o = np.asarray(obs, np.float64)
        return np.tanh((o[:, :, None] * W[None]).sum(1)).astype(np.float32)

    return act


def _zero_actor(obs):
    return np.zeros((obs.shape[0], 26), np.float32)


# ------------------------------------------------------------------ tests
def test_specs_seeded_and_counted():
    """2 objects x 7 types x 3 goals = 42 specs, the same on every call and different for another seed; every goal
    relocates the object (each evaluation type has L); a pair's goals are drawn from its own seed, so an infeasible pair
    (object 1 without enveloping grasps: no G goal) is skipped and listed, and the other pairs' goals do not change."""
    s = _sampler()
    specs, skipped = EV.episode_specs(s, goals=3, seed=0)
    assert len(specs) == 42 and skipped == []
    assert Counter((sp.obj, GO.TASKS[sp.task]) for sp in specs) == {(o, t): 3 for o in range(2) for t in GO.EVAL_TYPES}
    again, _ = EV.episode_specs(s, goals=3, seed=0)
    assert [_key(a) for a in specs] == [_key(b) for b in again]
    other, _ = EV.episode_specs(s, goals=3, seed=1)
    assert sum(_key(a) != _key(b) for a, b in zip(specs, other)) > 0.9 * len(specs)
    train, _ = EV.episode_specs(s, goals=3, seed=0, split="train")  # the split is part of the seed
    assert sum(_key(a) != _key(b) for a, b in zip(specs, train)) > 0.9 * len(specs)
    moved = []
    for sp in specs:
        g = s.grasp(sp.obj, sp.start)
        Rw = nprot.quat_to_mat(sp.wrist_quat)
        G0_p, G0_R = CENTRE + Rw @ g.object_in_wrist[:3], Rw @ nprot.quat_to_mat(g.object_in_wrist[3:])
        moved.append(np.linalg.norm(sp.G_p - G0_p) > 1e-6 or GO.rotation_angle(G0_R, sp.G_R) > 1e-6)
    assert np.mean(moved) > 0.95
    lib = {OBJ[0].oid: _lib()[OBJ[0].oid], OBJ[1].oid: grid_library(OBJ[1:], families=("pinch_across",))[OBJ[1].oid]}
    part, skipped = EV.episode_specs(_sampler(lib), goals=3, seed=0)
    assert skipped == [{"oid": OBJ[1].oid, "type": t} for t in G_TYPES]
    assert len(part) == 42 - 3 * len(G_TYPES)
    assert not any(sp.obj == 1 and "G" in GO.TASKS[sp.task] for sp in part)
    assert [_key(a) for a in part if a.obj == 0] == [_key(b) for b in specs if b.obj == 0]


def test_outcomes_do_not_depend_on_the_batch():
    """A row-wise NumPy actor, 16 specs, max_steps 30: each spec's outcome (success flags, drop, instability, steps) is
    the same with 8 worlds (half the specs queued behind others, in recycled worlds) as with 16 (one each)."""
    specs = EV.episode_specs(_sampler(), goals=2, seed=0)[0][:16]
    act = _rowwise_actor()
    a = EV.run_episodes(act, _env(8, 30), specs)
    b = EV.run_episodes(act, _env(16, 30), specs)
    assert len(a) == len(b) == 16
    assert all(set(o) == set(EV.OUTCOME_KEYS) for o in a)
    assert a == b
    assert len({o["steps"] for o in a}) > 1, (
        "fixture: every episode ended alike, which tests no spec-to-outcome mapping"
    )


def test_episode_limit_and_counts(monkeypatch):
    """A zero actor with max_steps 20 on 8 worlds and 14 specs: every spec finishes exactly once, within 20 steps;
    per type the outcomes add up (default successes, drops, unstable episodes and time-outs) and the summary's rates
    are those counts over the type's episodes."""
    env = _env(8, 20)
    specs, _ = EV.episode_specs(_sampler(), goals=1, seed=0)
    assert len(specs) == 14
    seen = []
    step = env.step

    def spy(action):
        rec, info = step(action)
        seen.extend(id(f["spec"]) for f in info["finished"])
        return rec, info

    monkeypatch.setattr(env, "step", spy)
    out = EV.run_episodes(_zero_actor, env, specs)
    assert Counter(seen) == Counter(id(s) for s in specs) and max(Counter(seen).values()) == 1
    assert all(1 <= o["steps"] <= 20 for o in out)
    assert not env.active.any() and not env.queue
    summ = EV.summarize(out, specs)
    assert summ["episodes"] == 14 and list(summ["types"]) == list(GO.EVAL_TYPES)
    for t, r in summ["types"].items():
        mine = [o for o, s in zip(out, specs) if GO.TASKS[s.task] == t]
        n = len(mine)
        assert r["episodes"] == n == 2
        assert r["n_default"] + r["n_drop"] + r["unstable"] + r["timeouts"] == n
        assert r["n_default"] == sum(o["success_default"] for o in mine)
        assert r["n_drop"] == sum(o["drop"] for o in mine) and r["unstable"] == sum(o["unstable"] for o in mine)
        assert r["timeouts"] == sum(o["steps"] == 20 and not (o["success_default"] or o["drop"] or o["unstable"])
                                    for o in mine)  # fmt: skip
        assert r["success_default"] == pytest.approx(100 * r["n_default"] / n)
        assert r["success_relaxed"] == pytest.approx(100 * r["n_relaxed"] / n)
        assert r["drop_rate"] == pytest.approx(100 * r["n_drop"] / n)
    assert sum(r["episodes"] for r in summ["types"].values()) == len(specs)


def _synthetic(rates: dict) -> tuple[list, list]:
    """Outcomes and specs with the given (default, relaxed) success counts out of 10 episodes per type."""
    outs, specs = [], []
    for t, (d, r) in rates.items():
        for k in range(10):
            specs.append(GO.EpisodeSpec(0, GO.TASKS.index(t), 0, np.array([1.0, 0, 0, 0]), 0, np.zeros(3), np.eye(3)))
            outs.append({"success_default": k < d, "success_relaxed": k < r, "drop": k >= 8, "unstable": False,
                         "steps": 40 if k < d else (12 if k >= 8 else 1200)})  # fmt: skip
    return outs, specs


def _cells(md: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip().strip("|").split("|")] for line in md.splitlines() if line.startswith("|")]


def test_table1_layout():
    """Table 1 from a synthetic summary: the 9 columns (types and group cells, in the paper's order) and 4 rows (ours
    and the paper's, default and relaxed); a group cell is the mean of its types' cells, RTGL is the full group; the
    paper's row holds PAPER in the group cells and nothing in the type cells. meets_target compares the default group
    success with TARGET."""
    rates = {"TL": (8, 9), "RL": (7, 8), "RTL": (6, 7), "GL": (5, 6), "TGL": (4, 5), "RGL": (3, 9), "RTGL": (6, 7)}
    summ = EV.summarize(*_synthetic(rates))
    assert summ["groups"]["same_type"]["success_default"] == pytest.approx(70.0)
    assert summ["groups"]["type_change"]["success_relaxed"] == pytest.approx(200 / 3)  # >= 61.0
    assert summ["meets_target"] == {"same_type": False, "type_change": False, "full": True, "all": False}
    assert summ["types"]["TL"]["steps_to_success"] == 40 and summ["types"]["TL"]["drop_rate"] == pytest.approx(20.0)
    rows = _cells(EV.table1(summ))
    assert rows[0][1:] == ["TL", "RL", "RTL", "same-type", "GL", "TGL", "RGL", "type change", "RTGL"]
    assert set("".join(rows[1])) <= set("-: ")  # the separator
    body = rows[2:]
    assert len(body) == 4 and all(len(r) == 10 for r in rows)
    assert [r[0] for r in body] == ["ours, default", "ours, relaxed", "paper, default", "paper, relaxed"]
    for row, i in ((body[0], 0), (body[1], 1)):
        v = dict(zip(rows[0][1:], row[1:]))
        for t in GO.EVAL_TYPES:
            assert float(v[t]) == pytest.approx(10 * rates[t][i])
        for col, members in (("same-type", ("TL", "RL", "RTL")), ("type change", ("GL", "TGL", "RGL"))):
            assert float(v[col]) == pytest.approx(np.mean([10 * rates[t][i] for t in members]), abs=0.05)
    for row, i in ((body[2], 0), (body[3], 1)):
        v = dict(zip(rows[0][1:], row[1:]))
        assert (float(v["same-type"]), float(v["type change"]), float(v["RTGL"])) == (
            EV.PAPER["same_type"][i], EV.PAPER["type_change"][i], EV.PAPER["full"][i])  # fmt: skip
        assert all(v[t] == "" for t in ("TL", "RL", "RTL", "GL", "TGL", "RGL"))
    sure = EV.summarize(*_synthetic({t: (9, 10) for t in GO.EVAL_TYPES}))
    assert sure["meets_target"]["all"]


def _checkpoint(run, it: int, wall: float, seed: int) -> None:
    mx.random.seed(seed)
    actor = Actor(141, 26)
    meta = {"iteration": it, "wall_time": wall, "sim_steps": 64 * it, "saved_at": "2026-11-30 12:00:00",
            "args": {"task": "dexgo"}}  # fmt: skip
    save_tree(str(run / f"ckpt_{it:06d}"), {"pi": flat(actor.parameters()), "meta": meta})


def test_all_mode_csv(tmp_path, monkeypatch):
    """--all over a run with two random-actor checkpoints (goals 1, train_goals 0, episodes cut to 20 steps; a test
    library with 2 of the 46 objects, the other 44 skipped for every type): each checkpoint gets its json and md, the
    csv has two rows by iteration with train_wall_h from the meta; a second --all evaluates nothing new."""
    root = tmp_path / "grasps"
    write_library(root, "test", _lib())
    run = tmp_path / "run"
    run.mkdir()
    _checkpoint(run, 200, 1800.0, 1)
    _checkpoint(run, 100, 900.0, 0)
    calls = []
    real = EV.evaluate_dexgo

    def short(*a, **k):
        calls.append(a)
        return real(*a, **k, max_steps=20)

    monkeypatch.setattr(EV, "evaluate_dexgo", short)
    argv = ["--all", str(run), "--grasp_library", str(root), "--goals", "1", "--train_goals", "0", "--envs", "16"]
    EV.main(argv)
    assert len(calls) == 2
    for it in (100, 200):
        res = json.load(open(run / f"ckpt_{it:06d}_dexgo_eval.json"))
        assert res["checkpoint"]["iteration"] == it and res["train"] is None
        t = res["test"]
        assert t["episodes"] == 14 and len(t["outcomes"]) == 14 and len(t["skipped"]) == 44 * 7
        assert set(t["types"]) == set(GO.EVAL_TYPES) and res["config"]["max_steps"] == 20
        md = (run / f"ckpt_{it:06d}_dexgo_eval.md").read_text()
        assert "| ours, default |" in md and "roll difference" in md and "U(1, 10)" in md
    text = (run / "dexgo_eval.csv").read_text()
    rows = list(csv.DictReader(text.splitlines()))
    assert [int(r["iteration"]) for r in rows] == [100, 200]
    assert [float(r["train_wall_h"]) for r in rows] == pytest.approx([0.25, 0.5])
    cols = ["iteration", "train_wall_h", *GO.EVAL_TYPES, *GO.GROUPS, *(f"{c}_relaxed" for c in (*GO.EVAL_TYPES,
            *GO.GROUPS)), "drop_rate", "meets_target"]  # fmt: skip
    assert list(rows[0])[: len(cols)] == cols
    assert all(r["meets_target"] in ("0", "1") for r in rows)
    EV.main(argv)
    assert len(calls) == 2 and (run / "dexgo_eval.csv").read_text() == text
