# SPDX-License-Identifier: Apache-2.0
"""DexGO's evaluation, Table 1 of arXiv 2611.36195 (implemented from the paper's description; DexGO has released no
code): a checkpoint's actor on the 46 held-out test objects x the seven goal types (TL, RL, RTL, GL, TGL, RGL, RTGL) x
16 seeded goals (5,152 episodes), success by the default and relaxed criteria per type and group, in Table 1's layout
against the paper's numbers and the targets (spec Goal 4: 90 % of the paper's default group success); then a pass over
the 123 training objects (x 7 types x train_goals goals, 4 by default).

Conditions (plan Call 8): sim.DexGoTaskEnv's eval mode. Each object has its own physics (no randomization), there
are no force pulses and no observation noise, and the actor is deterministic (its tanh mean; DexGO's actors have no
other action). An episode is one goal from a library grasp, the wrist at the workspace centre in a seeded orientation
(spec ruling 4). It ends at default success (5 consecutive control steps meeting reward.EVAL_CRITERIA["default"]), a
drop, instability or 1,200 control steps; relaxed success (5 consecutive steps of the relaxed criteria) is recorded on
the way. The wrist tracks its target as in the checkpoint's training run (its meta's args.wrist_track,
env.WRIST_TRACKS; snap for runs from before ruling P3-m) unless --wrist_track says otherwise, and its wrist translation step (args.wrist_pos_step; 0.03 m when
absent) unless --wrist_pos_step says otherwise; the JSON's config records both. Worlds take the next queued episode when theirs ends. An episode's outcome depends on its spec alone, not on the
batch or the world slot (sim's test_eval_independent_of_batch_and_slot). With an MLX actor, a different --envs can
round the actor's matmuls differently, so single episodes may differ between batch sizes; at a given --envs a run is
reproducible.

Goals (episode_specs): each (object, type) pair draws its goals from its own seed, default_rng([seed, split id, oid,
the type's index into goals.TASKS, k]) for goal k. A pair's goals therefore do not depend on the other objects, the
other types or the batch. An (object, type) pair the object's library cannot serve (no start grasp with an eligible
target, or an object without grasps) is skipped and listed (ruling T5-a), never raised.

Scoring (summarize), per type: episodes, default and relaxed success (%), drop rate (%), unstable episodes, time-outs
and the mean steps to default success. The outcomes are exclusive: default success, drop, unstable, time-out. An
unstable episode (the simulator broke) counts as a failure and is reported. Per group (goals.GROUPS: same-type = TL, RL,
RTL; type change = GL, TGL, RGL; full = RTGL), the mean of its types' rates, and whether its default success meets
TARGET. Table 1's RTGL column is the full group.

Reported with it (goal_findings: two Phase 1 findings, docs/dexgo_hillclimb.md):
    G goals' success binned by the |roll difference| of the start and target grasps (grasps.ROLL_BINS). Both grasp
        families hold the long axis along hand x, so a type change is also an in-hand roll by that difference.
    T goals' realized distance |d axial| between the start and target grasps (cm), per type, against the paper's U(1,
        10) cm (ruling T4P2-d: ours are shorter, the library's axial coverage), and success by distance.

    python -m supermimic_mlx.dex.dexgo.evaluate --ckpt logs/dexgo/run/ckpt_008000
    python -m supermimic_mlx.dex.dexgo.evaluate --all logs/dexgo/run

--ckpt PATH writes PATH_dexgo_eval.json (the summaries, findings, skipped pairs and every episode's outcome) and
PATH_dexgo_eval.md next to the checkpoint, the training objects included (--train_goals 4). --all RUN_DIR evaluates, in
iteration order, every ckpt_* without a _dexgo_eval.json, on the test objects only unless --train_goals is given (the
training-object pass is for chosen checkpoints, e.g. the final one), and keeps RUN_DIR/dexgo_eval.csv (one row per
evaluated checkpoint, by iteration, with its --goals and --envs: rows are comparable only at the same --envs). It then
prints the first checkpoint that meets all three targets with its training wall time: spec ruling 5's headline, which
counts only full evaluations (--goals 16; a reduced evaluation that meets them is named as a candidate). A checkpoint
whose meta has no finite wall_time is refused: it cannot carry a headline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import deque
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...checkpoint import checkpoint_paths
from .env import WRIST_TRACKS
from .goals import EVAL_TYPES, GROUPS, TASKS, EpisodeSpec, GoalSampler, circ, task_index
from .grasps import ROLL_BINS, grasp_coords, load_library
from .objects import ObjectParams, test_objects, train_objects

PAPER = {"same_type": (92.1, 94.7), "type_change": (67.8, 70.6), "full": (60.5, 63.1)}  # Table 1, default / relaxed
TARGET = {"same_type": 82.9, "type_change": 61.0, "full": 54.5}  # default success, 90 % of the paper's (spec Goal 4)
SPLIT_IDS = {"train": 0, "test": 1}
FULL_GOALS = 16  # goals per (object, type) in the full evaluation (spec ruling 5's headline)
OUTCOME_KEYS = ("success_default", "success_relaxed", "drop", "unstable", "steps")
COLUMNS = ("TL", "RL", "RTL", "same_type", "GL", "TGL", "RGL", "type_change", "RTGL")  # Table 1, left to right
HEADERS = {"same_type": "same-type", "type_change": "type change"}
PAPER_COLUMNS = {"same_type": "same_type", "type_change": "type_change", "RTGL": "full"}  # the paper's group cells
CRITERIA = ("success_default", "success_relaxed")
T_BINS = (("1-3", 0.0, 3.0), ("3-5", 3.0, 5.0), ("5-10", 5.0, math.inf))  # cm, realized |d axial| of T goals
PAPER_T = {"min": 1.0, "p10": 1.9, "median": 5.5, "p90": 9.1, "max": 10.0, "at_least_5cm": 5 / 9}  # U(1, 10) cm
CSV_NAME = "dexgo_eval.csv"
CSV_COLS = ["iteration", "train_wall_h", *EVAL_TYPES, *GROUPS, *(f"{c}_relaxed" for c in (*EVAL_TYPES, *GROUPS)),
            "drop_rate", "meets_target", "goals", "envs"]  # fmt: skip
EPS = 1e-9


# ------------------------------------------------------------------ episodes
def episode_specs(sampler: GoalSampler, types=EVAL_TYPES, goals: int = FULL_GOALS, seed: int = 0,
                  split: str = "test") -> tuple[list[EpisodeSpec], list[dict]]:  # fmt: skip
    """(specs, skipped): `goals` episodes for each of the sampler's objects and each type, object by object; the k-th of
    a pair from default_rng([seed, SPLIT_IDS[split], oid, task index, k]). skipped lists the pairs the object's library
    cannot serve, {"oid", "type"} each (ruling T5-a)."""
    if split not in SPLIT_IDS:
        raise ValueError(f"split must be one of {tuple(SPLIT_IDS)}, not {split!r}")
    specs, skipped = [], []
    for i, p in enumerate(sampler.objects):
        for name in types:
            t = task_index(name)
            if not sampler.feasible(i, t):
                skipped.append({"oid": p.oid, "type": TASKS[t]})
                continue
            for k in range(goals):
                specs.append(sampler.episode(i, t, np.random.default_rng([seed, SPLIT_IDS[split], p.oid, t, k])))
    return specs, skipped


def run_episodes(actor, env, specs: list[EpisodeSpec], log_every: int = 0) -> list[dict]:
    """Run every spec once in env (a DexGoTaskEnv in eval mode with no episode running) under actor (observation
    (N, 141) -> actions (N, 26), MLX or NumPy). The first N specs start at once, the rest are queued, and each world takes
    the next spec when its episode ends. Idle worlds step, but their outcomes are ignored. Returns each spec's outcome,
    in spec order: {success_default, success_relaxed, drop, unstable, steps}. log_every > 0 prints progress every that
    many control steps."""
    specs = list(specs)
    if env.train:
        raise ValueError("run_episodes needs an evaluation environment (DexGoTaskEnv mode 'eval')")
    if env.active.any() or env.queue:
        raise ValueError("the environment is still running episodes")
    if not specs:
        return []
    where: dict[int, deque] = {}
    for i, s in enumerate(specs):
        where.setdefault(id(s), deque()).append(i)
    out: list[dict | None] = [None] * len(specs)
    env.start_episodes(np.arange(min(env.N, len(specs))), specs)
    # all N worlds are busy until the queue is empty, then the last episodes need at most max_steps
    limit = -(-len(specs) * env.max_steps // env.N) + env.max_steps + 1
    left, steps, t0 = len(specs), 0, time.time()
    while left:
        if steps >= limit:
            raise RuntimeError(f"{left} of {len(specs)} episodes unfinished after {steps} control steps")
        _, info = env.step(np.asarray(actor(env.obs_history()), np.float32))
        steps += 1
        for f in info["finished"]:
            out[where[id(f["spec"])].popleft()] = {k: f[k] for k in OUTCOME_KEYS}
            left -= 1
        if log_every and steps % log_every == 0:
            done = len(specs) - left
            print(f"[dexgo-eval] {done}/{len(specs)} episodes after {steps} control steps of {env.N} worlds "
                  f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    return out


# ------------------------------------------------------------------ scoring
def _rate(n: int, d: int) -> float | None:
    return 100.0 * n / d if d else None


def _type_stats(outs: list[dict]) -> dict:
    n = len(outs)
    if any(o["success_default"] + o["drop"] + o["unstable"] > 1 for o in outs):
        raise ValueError("an outcome is more than one of default success, drop and unstable (they are exclusive)")
    nd, nr = sum(o["success_default"] for o in outs), sum(o["success_relaxed"] for o in outs)
    ndrop, nu = sum(o["drop"] for o in outs), sum(o["unstable"] for o in outs)
    steps = [o["steps"] for o in outs if o["success_default"]]
    return {"episodes": n, "success_default": _rate(nd, n), "success_relaxed": _rate(nr, n),
            "drop_rate": _rate(ndrop, n), "unstable": nu, "timeouts": n - nd - ndrop - nu,
            "steps_to_success": float(np.mean(steps)) if steps else None, "n_default": nd, "n_relaxed": nr,
            "n_drop": ndrop}  # fmt: skip


def summarize(outcomes: list[dict], specs: list[EpisodeSpec]) -> dict:
    """Per type (EVAL_TYPES' order first): episodes, success_default and success_relaxed (%), drop_rate (%), unstable
    and timeouts (episodes), steps_to_success (mean control steps over the default successes), and the counts n_default,
    n_relaxed and n_drop. Per group: the mean of its types' success rates, its target, meets_target (default success).
    meets_target: per group and "all". Overall: episodes, success rates, drop_rate, unstable. A rate with no episodes
    is None."""
    if len(outcomes) != len(specs):
        raise ValueError(f"{len(outcomes)} outcomes for {len(specs)} specs")
    by_type: dict[str, list[dict]] = {}
    for o, s in zip(outcomes, specs):
        by_type.setdefault(TASKS[s.task], []).append(o)
    order = [t for t in EVAL_TYPES if t in by_type] + [t for t in TASKS if t in by_type and t not in EVAL_TYPES]
    types = {t: _type_stats(by_type[t]) for t in order}
    groups = {}
    for g, members in GROUPS.items():
        have = [t for t in members if t in types]
        rec: dict = {"types": have}
        for c in CRITERIA:
            vals = [types[t][c] for t in have]
            rec[c] = float(np.mean(vals)) if vals else None
        rec["target"] = TARGET[g]
        rec["meets_target"] = rec["success_default"] is not None and rec["success_default"] >= TARGET[g] - EPS
        groups[g] = rec
    meets = {g: groups[g]["meets_target"] for g in GROUPS}
    meets["all"] = all(meets.values())
    total = _type_stats(list(outcomes))
    return {"episodes": len(outcomes), "types": types, "groups": groups, "meets_target": meets,
            "success_default": total["success_default"], "success_relaxed": total["success_relaxed"],
            "drop_rate": total["drop_rate"], "unstable": total["unstable"]}  # fmt: skip


def _coords(sampler: GoalSampler, obj: int, i: int) -> tuple[float, float]:
    """A grasp's measured (axial m, roll deg) (ruling R2-1), computed where the library stored none."""
    g = sampler.grasp(obj, i)
    return (g.axial_meas, g.roll_meas) if g.axial_meas is not None else grasp_coords(g.family, g.object_in_wrist)


def _success(outs: list[dict]) -> dict:
    n = len(outs)
    return {"episodes": n, **{c: _rate(sum(o[c] for o in outs), n) for c in CRITERIA}}


def _dist(x: list[float]) -> dict:
    if not x:
        return {"goals": 0}
    a = np.asarray(x, np.float64)
    return {"goals": len(a), "min": float(a.min()), "p10": float(np.percentile(a, 10)),
            "median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "max": float(a.max()),
            "mean": float(a.mean()), "at_least_5cm": float((a >= 5.0 - 1e-4).mean())}  # fmt: skip


def goal_findings(outcomes: list[dict], specs: list[EpisodeSpec], sampler: GoalSampler) -> dict:
    """The Phase 1 findings for the evaluated goals (sampler: the one the specs index). G_by_roll_difference: the G
    goals' success per |roll difference| bin of their start and target grasps. T_distance_cm: the T goals' realized
    |d axial| (cm), per type and over all, with the paper's U(1, 10) cm. T_by_distance: the T goals' success per
    distance bin."""
    G, T = [], []
    for o, s in zip(outcomes, specs):
        name = TASKS[s.task]
        (a0, r0), (a1, r1) = _coords(sampler, s.obj, s.start), _coords(sampler, s.obj, s.target)
        if "G" in name:
            G.append((abs(float(circ(r1 - r0))), o))
        if "T" in name:
            T.append((name, 100.0 * abs(a1 - a0), o))
    roll = {}
    for lo, hi in ROLL_BINS:
        sel = [o for d, o in G if d >= lo and (d < hi if hi < 180.0 else d <= hi)]
        roll[f"{lo:.0f}-{hi:.0f}"] = _success(sel)
    names = list(dict.fromkeys(n for n, _, _ in T))
    dist = {n: _dist([d for m, d, _ in T if m == n]) for n in names}
    dist["all"] = _dist([d for _, d, _ in T])
    by_bin = {label: _success([o for _, d, o in T if lo <= d < hi]) for label, lo, hi in T_BINS}
    return {"G_by_roll_difference": roll, "T_distance_cm": dist, "T_distance_paper": PAPER_T, "T_by_distance": by_bin}


def _outcome_rows(outcomes: list[dict], specs: list[EpisodeSpec], objects: list[ObjectParams]) -> list[dict]:
    return [{"oid": objects[s.obj].oid, "type": TASKS[s.task], "start": int(s.start), "target": int(s.target), **o}
            for o, s in zip(outcomes, specs)]  # fmt: skip


# ------------------------------------------------------------------ Table 1
def _fmt(v) -> str:
    return "-" if v is None else f"{v:.1f}"


def table1(summary: dict) -> str:
    """Table 1 as markdown: columns TL, RL, RTL, same-type, GL, TGL, RGL, type change, RTGL (success %); rows ours and
    the paper's, default and relaxed. The paper reports group cells only (RTGL is its full group)."""

    def ours(c: str) -> list[str]:
        return [_fmt(summary["groups"][k][c] if k in GROUPS else summary["types"].get(k, {}).get(c)) for k in COLUMNS]

    def paper(i: int) -> list[str]:
        return [f"{PAPER[PAPER_COLUMNS[k]][i]:.1f}" if k in PAPER_COLUMNS else "" for k in COLUMNS]

    rows = [["", *(HEADERS.get(k, k) for k in COLUMNS)], ["---"] * (len(COLUMNS) + 1),
            ["ours, default", *ours("success_default")], ["ours, relaxed", *ours("success_relaxed")],
            ["paper, default", *paper(0)], ["paper, relaxed", *paper(1)]]  # fmt: skip
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


# ------------------------------------------------------------------ evaluation
def _pass(policy, objects: list[ObjectParams], library: dict, split: str, num_envs: int, goals: int, seed: int,
          nthread: int | None, max_steps: int | None, verbose: bool, wrist_track: str, wrist_pos_step: float,
          substeps: int = 1) -> dict:  # fmt: skip
    """One split's evaluation: its objects that have grasps, every evaluation type, `goals` goals each. The episodes
    are spread evenly over the fewest rounds num_envs worlds allow (5,152 on 1,024 worlds: 6 rounds of 859 worlds), so
    when most episodes run to the step limit the last round does not step ~1,000 idle worlds for a few episodes."""
    served = [o for o in objects if library.get(o.oid)]
    if not served:
        raise ValueError(f"no {split} object has grasps in the library")
    from .sim import DexGoTaskEnv

    most = len(served) * len(EVAL_TYPES) * goals  # the episodes if no pair is skipped
    n = -(-most // -(-most // num_envs))
    env = DexGoTaskEnv(n, served, {o.oid: library[o.oid] for o in served}, seed=seed, mode="eval", nthread=nthread,
                       max_steps=max_steps, wrist_track=wrist_track, wrist_pos_step=wrist_pos_step,
                       substeps=substeps)  # fmt: skip
    specs, skipped = episode_specs(env.sampler, goals=goals, seed=seed, split=split)
    skipped += [{"oid": o.oid, "type": t} for o in objects if not library.get(o.oid) for t in EVAL_TYPES]
    skipped.sort(key=lambda r: (r["oid"], EVAL_TYPES.index(r["type"])))
    if verbose:
        print(f"[dexgo-eval] {split}: {len(served)} of {len(objects)} objects x {len(EVAL_TYPES)} types x {goals} "
              f"goals = {len(specs)} episodes on {n} worlds ({len(skipped)} (object, type) pairs skipped)", flush=True)  # fmt: skip
    t0 = time.time()
    outcomes = run_episodes(policy, env, specs, log_every=200 if verbose else 0)
    secs = time.time() - t0
    summ = summarize(outcomes, specs)
    summ.update(split=split, objects=len(objects), objects_with_grasps=len(served), goals=goals, worlds=n,
                max_steps=env.max_steps, skipped=skipped, findings=goal_findings(outcomes, specs, env.sampler),
                seconds=secs, episodes_per_minute=60.0 * len(specs) / max(secs, 1e-9),
                outcomes=_outcome_rows(outcomes, specs, served))  # fmt: skip
    return summ


def evaluate_dexgo(actor, library_root, num_envs: int = 1024, goals: int = FULL_GOALS, train_goals: int = 4,
                   seed: int = 0, nthread: int | None = None, *, max_steps: int | None = None,
                   verbose: bool = False, wrist_track: str = "snap", wrist_pos_step: float = 0.03,
                   substeps: int = 1) -> dict:  # fmt: skip
    """Evaluate actor (an MLX Actor, compiled here, or any observation -> action callable) on library_root's test split
    (46 objects x 7 types x goals) and, with train_goals > 0, its training split (123 x 7 x train_goals). Returns
    {"test": summary, "train": summary or None, "config", "paper", "target", "meets_target", "seconds"}. Each summary
    is summarize()'s plus the split's skipped pairs, goal_findings, timing and every episode's outcome. max_steps:
    None for the paper's 1,200 (a test hook); wrist_track: the simulator's wrist tracking (env.WRIST_TRACKS), the
    trained run's (evaluate_checkpoint reads it from the checkpoint's meta); wrist_pos_step: its translation step
    per control step at |a_p| = 1, m (ruling P3-p), likewise; substeps: the simulator's physics steps split into this
    many (env.DexGoEnv; 1, the scene's and every training run's), an evaluation-time A/B of MuJoCo's step size."""
    if num_envs < 1 or goals < 1:
        raise ValueError(f"num_envs ({num_envs}) and goals ({goals}) must be at least 1")
    policy = mx.compile(lambda o: actor(o)) if isinstance(actor, nn.Module) else actor
    root = Path(library_root)
    t0 = time.time()
    kw = dict(num_envs=num_envs, seed=seed, nthread=nthread, max_steps=max_steps, verbose=verbose,
              wrist_track=wrist_track, wrist_pos_step=wrist_pos_step, substeps=substeps)  # fmt: skip
    objs = test_objects()
    test = _pass(policy, objs, load_library(root / "test", objs), "test", goals=goals, **kw)
    train = None
    if train_goals > 0:
        objs = train_objects()
        train = _pass(policy, objs, load_library(root / "train", objs), "train", goals=train_goals, **kw)
    return {"test": test, "train": train, "meets_target": test["meets_target"], "paper": PAPER, "target": TARGET,
            "config": {"library": str(root), "num_envs": num_envs, "goals": goals, "train_goals": train_goals,
                       "seed": seed, "max_steps": test["max_steps"], "wrist_track": wrist_track,
                       "wrist_pos_step": wrist_pos_step, "substeps": substeps},
            "seconds": time.time() - t0}  # fmt: skip


# ------------------------------------------------------------------ report
def _yes(b: bool) -> str:
    return "met" if b else "not met"


def report_md(res: dict, name: str) -> str:
    """The evaluation as markdown: Table 1, the targets, per-type details, the Phase 1 findings, the training
    objects, the skipped pairs."""
    t, cfg = res["test"], res["config"]
    ck = res.get("checkpoint") or {}
    out = [f"# DexGO evaluation: {name}", ""]
    if ck:
        out += [f"Checkpoint: iteration {ck.get('iteration')}, {ck['train_wall_h']:.3f} h of training (saved "
                f"{ck.get('saved_at')}, {ck.get('sim_steps')} simulator steps); evaluated {res.get('evaluated_at')}.",
                ""]  # fmt: skip
    out += [f"Conditions (plan Call 8): {t['objects_with_grasps']} test objects x {len(EVAL_TYPES)} goal types x "
            f"{cfg['goals']} seeded goals = {t['episodes']} episodes, each object's own physics, no force pulses or "
            f"observation noise, the deterministic actor; an episode ends at default success, a drop or "
            f"{cfg['max_steps']} control steps, relaxed success is recorded on the way. {t['worlds']} worlds, "
            f"{t['seconds']:.0f} s ({t['episodes_per_minute']:.0f} episodes per minute), seed {cfg['seed']}, wrist "
            f"tracking {cfg.get('wrist_track', 'snap')}, translation step {100 * cfg.get('wrist_pos_step', 0.03):g} cm"
            + ("" if cfg.get("substeps", 1) == 1 else f", physics steps split in {cfg['substeps']}") + ".", "",
            "## Table 1: success (%) on the test objects", "", table1(t), ""]  # fmt: skip
    m = t["meets_target"]
    out += ["Targets (default success, 90 % of the paper's): "
            + ", ".join(f"{HEADERS.get(g, g)} >= {TARGET[g]} ({_yes(m[g])})" for g in GROUPS)
            + f"; all three: {'yes' if m['all'] else 'no'}.", ""]  # fmt: skip
    if cfg["goals"] < FULL_GOALS:
        out += [
            f"A reduced evaluation ({cfg['goals']} of {FULL_GOALS} goals per pair): spec ruling 5's headline needs the "
            "full one.",
            "",
        ]
    out += ["### Per goal type", "", "| type | episodes | default % | relaxed % | drops % | unstable | time-outs | "
            "steps to success |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, r in t["types"].items():
        st = "-" if r["steps_to_success"] is None else f"{r['steps_to_success']:.0f}"
        out.append(f"| {k} | {r['episodes']} | {_fmt(r['success_default'])} | {_fmt(r['success_relaxed'])} | "
                   f"{_fmt(r['drop_rate'])} | {r['unstable']} | {r['timeouts']} | {st} |")  # fmt: skip
    out += [f"| all | {t['episodes']} | {_fmt(t['success_default'])} | {_fmt(t['success_relaxed'])} | "
            f"{_fmt(t['drop_rate'])} | {t['unstable']} | | |", ""]  # fmt: skip
    out += _findings_md(t["findings"])
    tr = res.get("train")
    if tr:
        out += [f"## Training objects ({tr['objects_with_grasps']} objects x {len(EVAL_TYPES)} types x {tr['goals']} "
                f"goals = {tr['episodes']} episodes, {tr['seconds']:.0f} s)", "", table1(tr), "",
                f"Drops {_fmt(tr['drop_rate'])} %, unstable {tr['unstable']}; test objects: drops "
                f"{_fmt(t['drop_rate'])} %, unstable {t['unstable']}.", ""]  # fmt: skip
    for label, s in (("test", t), ("training", tr)):
        if not s:
            continue
        sk = s["skipped"]
        out += [f"## Skipped (object, goal type) pairs, {label} objects (ruling T5-a)", ""]
        if not sk:
            out += ["None.", ""]
            continue
        by_type = {ty: [r["oid"] for r in sk if r["type"] == ty] for ty in EVAL_TYPES}
        out += [f"{len(sk)} pairs:", ""] + [f"- {ty}: oids {v}" for ty, v in by_type.items() if v] + [""]
    return "\n".join(out)


def _findings_md(f: dict) -> list[str]:
    out = ["### Grasp-type change by the pair's roll difference", "",
           "G goals (GL, TGL, RGL, RTGL) binned by the |roll difference| (deg) of their start and target grasps: a type "
           "change is also an in-hand roll by that difference (Phase 1: the pairs' mean object-to-hand rotation per bin "
           "is 14 / 30 / 66 / 136 deg).", "", "| roll difference | episodes | default % | relaxed % |",
           "|---|---|---|---|"]  # fmt: skip
    for k, r in f["G_by_roll_difference"].items():
        out.append(f"| {k} deg | {r['episodes']} | {_fmt(r['success_default'])} | {_fmt(r['success_relaxed'])} |")
    p = f["T_distance_paper"]
    out += ["", "### T distances of the evaluated goals", "",
            "Realized |d axial| (cm) between the start and target grasps of the T goals, against the paper's U(1, 10) "
            "cm: ours are shorter (ruling T4P2-d, the library's axial coverage), so the T types are easier than the "
            "paper's.", "", "| type | goals | min | p10 | median | p90 | max | >= 5 cm |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, d in f["T_distance_cm"].items():
        if not d["goals"]:
            continue
        out.append(f"| {k} | {d['goals']} | {d['min']:.1f} | {d['p10']:.1f} | {d['median']:.1f} | {d['p90']:.1f} | "
                   f"{d['max']:.1f} | {100 * d['at_least_5cm']:.0f} % |")  # fmt: skip
    out += [f"| paper, U(1, 10) | | {p['min']:.1f} | {p['p10']:.1f} | {p['median']:.1f} | {p['p90']:.1f} | "
            f"{p['max']:.1f} | {100 * p['at_least_5cm']:.0f} % |", "",
            "| T distance | episodes | default % | relaxed % |", "|---|---|---|---|"]  # fmt: skip
    for k, r in f["T_by_distance"].items():
        out.append(f"| {k} cm | {r['episodes']} | {_fmt(r['success_default'])} | {_fmt(r['success_relaxed'])} |")
    return out + [""]


# ------------------------------------------------------------------ checkpoints
def _base(path: str) -> str:
    for suffix in (".safetensors", ".json"):
        path = path.removesuffix(suffix)
    return path


def _write(path: str, text: str) -> None:
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def checkpoint_wrist_track(meta: dict) -> str:
    """The wrist tracking a checkpoint's run trained with (its meta's args; "snap" for a run from before the option,
    ruling P3-m)."""
    return (meta.get("args") or {}).get("wrist_track", "snap")


def checkpoint_wrist_pos_step(meta: dict) -> float:
    """The wrist translation step (m per control step) a checkpoint's run trained with (its meta's args; 0.03, the
    paper's, for a run from before the option, ruling P3-p)."""
    return (meta.get("args") or {}).get("wrist_pos_step", 0.03)


def eval_base(base: str, substeps: int = 1) -> str:
    """The evaluation files' path without extension: base_dexgo_eval, or base_dexgo_eval_subN for substeps N > 1."""
    return base + "_dexgo_eval" + ("" if substeps == 1 else f"_sub{substeps}")


def evaluate_checkpoint(base: str, a) -> dict:
    """Evaluate the checkpoint `base` (ckpt_NNNNNN) with the CLI's options a; write base_dexgo_eval.md, then
    base_dexgo_eval.json (its presence marks the checkpoint evaluated). The simulator tracks the wrist as the run
    trained (checkpoint_wrist_track) unless a.wrist_track says otherwise. ValueError, before any evaluation, if the
    checkpoint's meta has no finite wall_time (the headline is its training time)."""
    from ..networks import load_actor_checkpoint

    with open(base + ".json") as f:
        meta = json.load(f)
    wall = meta.get("wall_time")
    if isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall):
        raise ValueError(f"{base}.json: wall_time is {wall!r}, not a finite number of training seconds")
    wall = float(wall)
    track = getattr(a, "wrist_track", None) or checkpoint_wrist_track(meta)
    step = getattr(a, "wrist_pos_step", None)
    step = checkpoint_wrist_pos_step(meta) if step is None else step
    sub = getattr(a, "substeps", 1)
    res = evaluate_dexgo(load_actor_checkpoint(base), a.grasp_library, num_envs=a.envs, goals=a.goals,
                         train_goals=a.train_goals, seed=a.seed, verbose=True, wrist_track=track,
                         wrist_pos_step=step, substeps=sub)  # fmt: skip
    res["checkpoint"] = {"path": base, "iteration": meta.get("iteration"), "wall_time": wall,
                         "train_wall_h": wall / 3600.0, "sim_steps": meta.get("sim_steps"),
                         "saved_at": meta.get("saved_at")}  # fmt: skip
    res["evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = eval_base(base, sub)  # another step size writes beside the checkpoint's own evaluation, not over it
    _write(out + ".md", report_md(res, os.path.basename(base)))
    _write(out + ".json", json.dumps(res, indent=1))
    return res


def _num(v) -> str:
    return "" if v is None else f"{v:.2f}"


def csv_row(res: dict) -> dict:
    """A checkpoint's row of dexgo_eval.csv (CSV_COLS) from its evaluation (the test objects)."""
    t, ck = res["test"], res["checkpoint"]
    row = {"iteration": int(ck["iteration"]), "train_wall_h": f"{ck['train_wall_h']:.6f}"}
    for c, suffix in (("success_default", ""), ("success_relaxed", "_relaxed")):
        row.update({f"{k}{suffix}": _num(t["types"].get(k, {}).get(c)) for k in EVAL_TYPES})
        row.update({f"{g}{suffix}": _num(t["groups"][g][c]) for g in GROUPS})
    row.update(drop_rate=_num(t["drop_rate"]), meets_target=int(t["meets_target"]["all"]), goals=res["config"]["goals"],
               envs=res["config"]["num_envs"])  # fmt: skip
    return row


def update_csv(run_dir: str) -> list[dict]:
    """RUN_DIR/dexgo_eval.csv: its rows, with each checkpoint's _dexgo_eval.json (the source where both exist) added,
    sorted by iteration and written atomically in CSV_COLS (a row from an older layout keeps its values, a column it
    lacks stays empty). Returns the rows."""
    path = os.path.join(run_dir, CSV_NAME)
    rows: dict[int, dict] = {}
    if os.path.exists(path):
        with open(path) as f:
            rows = {int(r["iteration"]): r for r in csv.DictReader(f)}
    for p in checkpoint_paths(run_dir):
        js = _base(p) + "_dexgo_eval.json"
        if os.path.exists(js):
            with open(js) as f:
                r = csv_row(json.load(f))
            rows[r["iteration"]] = r
    out = [rows[k] for k in sorted(rows)]
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    os.replace(path + ".tmp", path)
    return out


def headline(rows: list[dict]) -> str:
    """Spec ruling 5's headline from dexgo_eval.csv's rows: the first checkpoint whose full evaluation meets all three
    targets, with its training wall time."""
    lines = [f"{'iteration':>9} {'train h':>8} {'same-type':>9} {'type chg':>9} {'full':>6} {'drops':>6} goals envs"]
    for r in rows:
        lines.append(f"{r['iteration']:>9} {float(r['train_wall_h']):8.3f} {r['same_type']:>9} {r['type_change']:>9} "
                     f"{r['full']:>6} {r['drop_rate']:>6} {r['goals']:>5} {r.get('envs') or '-'}")  # fmt: skip
    envs = sorted({str(r.get("envs") or "-") for r in rows})
    if len(envs) > 1:
        lines.append(f"note: rows evaluated at different --envs ({', '.join(envs)}) are not strictly comparable")
    meets = [r for r in rows if str(r["meets_target"]) == "1"]
    full = [r for r in meets if int(r["goals"]) >= FULL_GOALS]
    targets = " / ".join(f"{TARGET[g]}" for g in GROUPS)
    if full:
        r = full[0]
        lines.append(f"headline (spec ruling 5): ckpt_{int(r['iteration']):06d} is the first to meet all three targets "
                     f"({targets}) in a full evaluation, at {float(r['train_wall_h']):.3f} h of training")  # fmt: skip
    else:
        lines.append(f"no full evaluation ({FULL_GOALS} goals per pair) meets all three targets ({targets}) yet")
    if meets and (not full or int(meets[0]["iteration"]) < int(full[0]["iteration"])):
        lines.append(f"candidate: ckpt_{int(meets[0]['iteration']):06d} meets them in a reduced evaluation "
                     f"({meets[0]['goals']} goals per pair): re-run it with --goals {FULL_GOALS}")  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="DexGO's Table 1 evaluation of supermimic_mlx.dex.train --task dexgo checkpoints"
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="a checkpoint (ckpt_NNNNNN): writes ckpt_NNNNNN_dexgo_eval.json and .md next to it")
    g.add_argument("--all", metavar="RUN_DIR", help="every ckpt_* of the run without a _dexgo_eval.json, then "
                   f"RUN_DIR/{CSV_NAME} and the first checkpoint that meets all three targets")  # fmt: skip
    p.add_argument("--grasp_library", default="data/dexgo/grasps", help="the library root (its test and train splits)")
    p.add_argument(
        "--envs", type=int, default=1024, help="at most this many worlds (episodes spread evenly over rounds)"
    )
    p.add_argument("--goals", type=int, default=FULL_GOALS, help="goals per (test object, type)")
    p.add_argument("--train_goals", type=int, default=None, help="goals per (training object, type); 0 skips them "
                   "(default: 4 with --ckpt, 0 with --all)")  # fmt: skip
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wrist_track", default=None, choices=WRIST_TRACKS, help="the simulator's wrist tracking (default: "
                   "each checkpoint's run's, from its meta; snap for runs from before the option)")  # fmt: skip
    p.add_argument("--wrist_pos_step", type=float, default=None, help="the wrist's translation step, m per control "
                   "step at |a_p| = 1 (default: each checkpoint's run's, from its meta; 0.03 for runs from before "
                   "the option)")  # fmt: skip
    p.add_argument("--substeps", type=int, default=1, help="split each physics step into this many (1: the scene's "
                   "1/120 s, as every run trained); with N > 1 the files are ckpt_NNNNNN_dexgo_eval_subN.json / .md")  # fmt: skip
    a = p.parse_args(argv)
    if a.substeps < 1:
        p.error(f"--substeps must be at least 1, got {a.substeps}")
    if a.all and a.substeps != 1:
        p.error("--substeps is for --ckpt (an A/B of one checkpoint), not --all")
    if a.train_goals is None:
        a.train_goals = 4 if a.ckpt else 0
    if a.ckpt:
        base = _base(a.ckpt)
        res = evaluate_checkpoint(base, a)
        print(table1(res["test"]))
        print(f"[dexgo-eval] wrote {eval_base(base, a.substeps)}.json and .md ({res['seconds']:.0f} s)", flush=True)
        return
    paths = checkpoint_paths(a.all)
    # a checkpoint being written has its weights before its meta (checkpoint.save_tree): it waits for the next call
    todo = [b for b in map(_base, paths) if os.path.exists(b + ".json") and not os.path.exists(b + "_dexgo_eval.json")]
    print(f"[dexgo-eval] {a.all}: {len(paths)} checkpoints, {len(todo)} to evaluate", flush=True)
    for base in todo:
        res = evaluate_checkpoint(base, a)
        update_csv(a.all)
        print(f"[dexgo-eval] {os.path.basename(base)}:\n{table1(res['test'])}", flush=True)
    print(headline(update_csv(a.all)), flush=True)


if __name__ == "__main__":
    main()
