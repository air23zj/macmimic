"""DexGO's evaluation (supermimic_mlx.dex.dexgo.evaluate): seeded episode specs per (object, goal type), an infeasible
pair skipped and listed (ruling T5-a); per-spec outcomes independent of the batch; every spec finishing exactly once
within the episode limit; Table 1's layout; the --all mode's csv over a run's checkpoints. Grid helper libraries (no
data/ reads), at most 16 worlds on one thread."""

import csv
import functools
import json
import math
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
    assert any(o["drop"] for o in a) and any(o["steps"] == 30 and not o["drop"] for o in a)  # drops and time-outs
    summ = EV.summarize(a, specs)
    assert all(r["timeouts"] >= 0 for r in summ["types"].values())
    assert sum(r["n_default"] + r["n_drop"] + r["unstable"] + r["timeouts"] for r in summ["types"].values()) == 16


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
        assert r["episodes"] == n == 2 and r["timeouts"] >= 0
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
            drop = k >= max(d, 8)  # the last two episodes drop unless they succeeded (the outcomes are exclusive)
            outs.append({"success_default": k < d, "success_relaxed": k < r, "drop": drop, "unstable": False,
                         "steps": 40 if k < d else (12 if drop else 1200)})  # fmt: skip
    return outs, specs


def test_outcome_categories_exclusive():
    """Default success, drop, unstable and time-out partition the episodes: a drop on the last step is a drop, not a
    time-out, so time-outs are never negative; an outcome claiming two of them is refused."""
    base = {"success_default": False, "success_relaxed": False, "drop": False, "unstable": False, "steps": 1200}
    outs = [base, {**base, "drop": True}, {**base, "unstable": True, "steps": 7},
            {**base, "success_default": True, "success_relaxed": True, "steps": 50}]  # fmt: skip
    specs = _synthetic({"RL": (0, 0)})[1][:4]
    r = EV.summarize(outs, specs)["types"]["RL"]
    assert (r["n_default"], r["n_drop"], r["unstable"], r["timeouts"]) == (1, 1, 1, 1)
    with pytest.raises(ValueError, match="exclusive"):
        EV.summarize([{**base, "drop": True, "unstable": True}], specs[:1])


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


def _checkpoint(run, it: int, wall, seed: int, **args) -> None:
    """A random-actor checkpoint; wall None leaves wall_time out of its meta; args: more of the meta's run args."""
    mx.random.seed(seed)
    actor = Actor(141, 26)
    meta = {"iteration": it, "wall_time": wall, "sim_steps": 64 * it, "saved_at": "2026-11-30 12:00:00",
            "args": {"task": "dexgo", **args}}  # fmt: skip
    if wall is None:
        del meta["wall_time"]
    save_tree(str(run / f"ckpt_{it:06d}"), {"pi": flat(actor.parameters()), "meta": meta})


def test_all_mode_csv(tmp_path, monkeypatch):
    """--all over a run with two random-actor checkpoints (goals 1, episodes cut to 20 steps; a test library with 2 of
    the 46 objects, the other 44 skipped for every type) and a dexgo_eval.csv in the earlier layout (no envs column)
    holding a row of a checkpoint no longer there: --all defaults to no training-object pass; each checkpoint gets its
    json and md; the csv keeps the old row (envs empty) and adds two rows, by iteration, with train_wall_h from the
    meta, the goals and the --envs; a second --all evaluates nothing new."""
    root = tmp_path / "grasps"
    write_library(root, "test", _lib())
    run = tmp_path / "run"
    run.mkdir()
    _checkpoint(run, 200, 1800.0, 1)
    _checkpoint(run, 100, 900.0, 0)
    old_cols = EV.CSV_COLS[: EV.CSV_COLS.index("envs")]
    old = {c: "" for c in old_cols} | {"iteration": "50", "train_wall_h": "0.100000", "same_type": "1.00",
                                       "drop_rate": "90.00", "meets_target": "0", "goals": "16"}  # fmt: skip
    with open(run / "dexgo_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, old_cols)
        w.writeheader()
        w.writerow(old)
    calls = []
    real = EV.evaluate_dexgo

    def short(*a, **k):
        calls.append(k)
        return real(*a, **k, max_steps=20)

    monkeypatch.setattr(EV, "evaluate_dexgo", short)
    argv = ["--all", str(run), "--grasp_library", str(root), "--goals", "1", "--envs", "16"]
    EV.main(argv)
    assert len(calls) == 2 and all(k["train_goals"] == 0 for k in calls)
    for it in (100, 200):
        res = json.load(open(run / f"ckpt_{it:06d}_dexgo_eval.json"))
        assert res["checkpoint"]["iteration"] == it and res["train"] is None
        t = res["test"]
        assert t["episodes"] == 14 and len(t["outcomes"]) == 14 and len(t["skipped"]) == 44 * 7
        assert set(t["types"]) == set(GO.EVAL_TYPES) and res["config"]["max_steps"] == 20
        assert res["config"]["wrist_track"] == "snap"  # a run from before the option (ruling P3-m)
        md = (run / f"ckpt_{it:06d}_dexgo_eval.md").read_text()
        assert "| ours, default |" in md and "roll difference" in md and "U(1, 10)" in md
    text = (run / "dexgo_eval.csv").read_text()
    rows = list(csv.DictReader(text.splitlines()))
    assert [int(r["iteration"]) for r in rows] == [50, 100, 200]
    assert rows[0] == old | {"envs": ""}
    assert [float(r["train_wall_h"]) for r in rows[1:]] == pytest.approx([0.25, 0.5])
    cols = ["iteration", "train_wall_h", *GO.EVAL_TYPES, *GO.GROUPS, *(f"{c}_relaxed" for c in (*GO.EVAL_TYPES,
            *GO.GROUPS)), "drop_rate", "meets_target", "goals", "envs"]  # fmt: skip
    assert list(rows[0]) == cols
    assert all(r["meets_target"] in ("0", "1") and (r["goals"], r["envs"]) == ("1", "16") for r in rows[1:])
    EV.main(argv)
    assert len(calls) == 2 and (run / "dexgo_eval.csv").read_text() == text


class _Stop(Exception):
    pass


def test_ckpt_mode_wall_time_and_defaults(tmp_path, monkeypatch):
    """--ckpt refuses, before evaluating, a checkpoint whose meta has no finite wall_time (missing, NaN, a string): it
    could not carry a headline; with a valid one it runs the training-object pass by default (train_goals 4)."""
    calls = []

    def stub(*a, **k):
        calls.append(k)
        raise _Stop

    monkeypatch.setattr(EV, "evaluate_dexgo", stub)
    for it, wall in ((1, None), (2, float("nan")), (3, "1.0")):
        _checkpoint(tmp_path, it, wall, 0)
        with pytest.raises(ValueError, match="wall_time"):
            EV.main(["--ckpt", str(tmp_path / f"ckpt_{it:06d}")])
    assert math.isnan(json.load(open(tmp_path / "ckpt_000002.json"))["wall_time"]) and not calls
    assert not list(tmp_path.glob("*_dexgo_eval.*"))
    _checkpoint(tmp_path, 4, 60.0, 0)
    with pytest.raises(_Stop):
        EV.main(["--ckpt", str(tmp_path / "ckpt_000004")])
    assert calls[-1]["train_goals"] == 4
    with pytest.raises(_Stop):
        EV.main(["--ckpt", str(tmp_path / "ckpt_000004"), "--train_goals", "0"])
    assert calls[-1]["train_goals"] == 0


def test_ckpt_mode_uses_the_runs_wrist_track(tmp_path, monkeypatch):
    """Ruling P3-m: the evaluation simulates the wrist tracking the checkpoint's run trained with (its meta's args),
    snap for a run from before the option; --wrist_track overrides it."""
    calls = []

    def stub(*a, **k):
        calls.append(k)
        raise _Stop

    monkeypatch.setattr(EV, "evaluate_dexgo", stub)
    _checkpoint(tmp_path, 1, 60.0, 0)
    _checkpoint(tmp_path, 2, 60.0, 0, wrist_track="ramp")
    for argv, want in ((["--ckpt", str(tmp_path / "ckpt_000001")], "snap"),
                       (["--ckpt", str(tmp_path / "ckpt_000002")], "ramp"),
                       (["--ckpt", str(tmp_path / "ckpt_000002"), "--wrist_track", "soft"], "soft"),
                       (["--ckpt", str(tmp_path / "ckpt_000001"), "--wrist_track", "ramp"], "ramp")):  # fmt: skip
        with pytest.raises(_Stop):
            EV.main(argv)
        assert calls[-1]["wrist_track"] == want, argv
    with pytest.raises(SystemExit):
        EV.main(["--ckpt", str(tmp_path / "ckpt_000001"), "--wrist_track", "pd"])


def test_ckpt_mode_uses_the_runs_wrist_pos_step(tmp_path, monkeypatch):
    """Ruling P3-p: the evaluation uses the checkpoint's run's wrist_pos_step (its meta's args), 0.03 for a run from
    before the option; --wrist_pos_step overrides it."""
    calls = []

    def stub(*a, **k):
        calls.append(k)
        raise _Stop

    monkeypatch.setattr(EV, "evaluate_dexgo", stub)
    _checkpoint(tmp_path, 1, 60.0, 0)
    _checkpoint(tmp_path, 2, 60.0, 0, wrist_pos_step=0.015)
    assert EV.checkpoint_wrist_pos_step({}) == EV.checkpoint_wrist_pos_step({"args": {}}) == 0.03
    for argv, want in ((["--ckpt", str(tmp_path / "ckpt_000001")], 0.03),
                       (["--ckpt", str(tmp_path / "ckpt_000002")], 0.015),
                       (["--ckpt", str(tmp_path / "ckpt_000002"), "--wrist_pos_step", "0.03"], 0.03),
                       (["--ckpt", str(tmp_path / "ckpt_000001"), "--wrist_pos_step", "0.02"], 0.02)):  # fmt: skip
        with pytest.raises(_Stop):
            EV.main(argv)
        assert calls[-1]["wrist_pos_step"] == want, argv


def test_config_and_report_record_the_wrist_pos_step(tmp_path):
    """The JSON config records wrist_pos_step and the conditions sentence names it next to the wrist tracking."""
    write_library(tmp_path, "test", _lib())
    res = EV.evaluate_dexgo(_rowwise_actor(), tmp_path, num_envs=8, goals=1, train_goals=0, max_steps=2,
                            wrist_track="ramp2", wrist_pos_step=0.015)  # fmt: skip
    assert res["config"]["wrist_pos_step"] == 0.015
    assert "tracking ramp2, translation step 1.5 cm" in EV.report_md(res, "x")


def test_ckpt_mode_substeps(tmp_path, monkeypatch):
    """--substeps (default 1) reaches the evaluation; it is refused below 1 and with --all; N > 1 writes beside the
    checkpoint's own evaluation (eval_base: _dexgo_eval_subN), never over it."""
    calls = []

    def stub(*a, **k):
        calls.append(k)
        raise _Stop

    monkeypatch.setattr(EV, "evaluate_dexgo", stub)
    _checkpoint(tmp_path, 1, 60.0, 0)
    for argv, want in ((["--ckpt", str(tmp_path / "ckpt_000001")], 1),
                       (["--ckpt", str(tmp_path / "ckpt_000001"), "--substeps", "4"], 4)):  # fmt: skip
        with pytest.raises(_Stop):
            EV.main(argv)
        assert calls[-1]["substeps"] == want, argv
    for argv in (["--ckpt", str(tmp_path / "ckpt_000001"), "--substeps", "0"], ["--all", str(tmp_path), "--substeps", "2"]):
        with pytest.raises(SystemExit):
            EV.main(argv)
    assert EV.eval_base("r/ckpt_000001") == "r/ckpt_000001_dexgo_eval"
    assert EV.eval_base("r/ckpt_000001", 4) == "r/ckpt_000001_dexgo_eval_sub4"


def test_config_and_report_record_the_substeps(tmp_path):
    """The JSON config records substeps; the conditions sentence names a split step and stays as it was at 1."""
    write_library(tmp_path, "test", _lib())
    for sub, said in ((1, False), (2, True)):
        res = EV.evaluate_dexgo(_rowwise_actor(), tmp_path, num_envs=8, goals=1, train_goals=0, max_steps=2,
                                wrist_track="ramp2", wrist_pos_step=0.015, substeps=sub)  # fmt: skip
        assert res["config"]["substeps"] == sub
        md = EV.report_md(res, "x")
        assert ("physics steps split in 2" in md) == said and "translation step 1.5 cm" in md
