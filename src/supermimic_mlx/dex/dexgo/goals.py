# SPDX-License-Identifier: Apache-2.0
"""DexGO's goals (arXiv 2611.36195, implemented from the paper's description; DexGO has released no code): the 15
capability combinations of R (in-hand rotation), T (axial translation), G (grasp-type change) and L (relocation), and
the goal sampler that turns the grasp library (grasps.py) into them.

A goal is a target grasp C* (the object's pose in the wrist frame and the finger joints, a library grasp of the same
object) and a target object pose G* in the world. An episode starts from a library grasp C0 with the wrist at the
workspace centre in a uniform random orientation, so the object starts at G0 = wrist o C0; a goal reached chains into
the next one, which starts from the previous target grasp and G*.

Eligible targets (plan Call 5), from the grasps' measured coordinates (ruling R2-1: grasp_coords, axial_meas /
roll_meas; the nominal axial only for end_side). Every task keeps the start's end side (grasps.end_side): the library
holds a grasp on the other side of the object's centre end-reversed, so a target there is an end-over-end flip, not
the task (Review Focus 3). Comparisons allow 1e-6.

    component         type         |d axial|                 |d azimuth| (circular)
    none of T / R / G same         <= SAME_AXIAL (1 cm)      <= SAME_AZIMUTH (15 deg)
    T                 (as base)    in T_RANGE (1-10 cm)      (as base)
    R                 (as base)    (as base)                 in [R_MIN, R_SAMPLE max] (15-150 deg)
    G                 other type   <= G_AXIAL (3 cm) unless T   any unless R

L alone keeps the grasp: its only eligible target is the start itself. G draws a uniform random partner of the other
type near the same end (ruling T4-d), never the nearest one in rotation (~15 deg away): both families hold the long
axis along hand x, so a G pair is a type change plus an in-hand roll by the difference of the two grasps' rolls.

Target choice: draw the components' offsets, score every eligible grasp d = (T ? ((d axial - s_ax) / 1 cm)^2 : 0) +
(R ? (circ(d azimuth - s_az) / 15 deg)^2 : 0) and draw uniformly among those within TIE of the best; G or L alone is
thus a uniform draw. R: s_az = +-U(0, 150) deg. T (ruling T4P2-a; the paper's U(1, 10) cm, which a start's own end side
of the library often cannot reach, so the sampler must not fall back to short slides): the direction along the axis
uniformly among those with an eligible target, s_ax = U(1 cm, min(10 cm, the farthest eligible target that way)), only
the targets that way scored; and a T task's start is drawn (within its type) with probability proportional to its
reach, the farthest eligible target, so that long slides are not starved. What gap to U(1, 10) cm remains is the
library's axial coverage (goal_report shows it).

Relocation (L): G* = (p0 + d u, exp(theta k) R0), d ~ U(0, 0.6 m), u uniform on the sphere, theta ~ U(0, 120 deg), k a
uniform axis; u is redrawn while the object centre would end below MIN_OBJECT_Z or more than L_MAX_FROM_CENTRE from the
workspace centre (ruling T4P2-e: chained L goals would otherwise random-walk away, 36 % beyond 1.5 m after 20, and an
episode past 3 m is discarded as unstable). The direction towards the centre always satisfies both from a p0 that
does, so d stays U(0, 0.6); after RELOCATE_TRIES draws (or from a p0 outside the bounds) the point is pulled towards
the centre until it satisfies them. Without L, G* = G0 exactly.

Run as ``python -m supermimic_mlx.dex.dexgo.goals --library data/dexgo/grasps --split train --samples 200`` for the
goal report: the realized ranges per task (T, R, L against the paper's; for G the object-to-hand rotation and finger
change, T4-h, binned by the pair's roll difference) and the objects infeasible per task (ruling T5-a).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ... import nprot
from . import scene as sc
from .grasps import AZIMUTH_STEP, PAIR_AXIAL, ROLL_BINS, TYPES, Grasp, end_side, grasp_coords, load_library
from .objects import ObjectParams, test_objects, train_objects

TASKS = ("R", "T", "G", "L", "RT", "RG", "RL", "TG", "TL", "GL", "RTG", "RTL", "RGL", "TGL", "RTGL")
EVAL_TYPES = ("TL", "RL", "RTL", "GL", "TGL", "RGL", "RTGL")
GROUPS = {"same_type": ("TL", "RL", "RTL"), "type_change": ("GL", "TGL", "RGL"), "full": ("RTGL",)}

T_RANGE = (0.01, 0.10)  # m, |d axial| of T
R_SAMPLE = (0.0, 150.0)  # deg, the R offset's magnitude; its upper end bounds |d azimuth|
R_MIN = AZIMUTH_STEP  # deg (15): R changes the azimuth by at least one grid step
SAME_AXIAL = 0.01  # m, |d axial| without T or G
SAME_AZIMUTH = 15.0  # deg, |d azimuth| without R or G
G_AXIAL = PAIR_AXIAL  # m (0.03), |d axial| of G without T: "near the same end"
L_DIST = (0.0, 0.6)  # m
L_ANGLE = (0.0, 120.0)  # deg
MIN_OBJECT_Z = 0.35  # m, the lowest object centre an L target may have
L_MAX_FROM_CENTRE = 0.8  # m, the farthest an L target's object centre may be from the workspace centre (T4P2-e)
TIE = 0.25  # score margin of the uniform draw among the best targets
EPS = 1e-6
SCORE_AXIAL = 0.01  # m, the score's axial scale (one grid step)
SCORE_AZIMUTH = AZIMUTH_STEP  # deg, its azimuth scale
RELOCATE_TRIES = 100
_CHUNK = 256  # start rows per block when precomputing has_target


def flags(task: int | str) -> tuple[bool, bool, bool, bool]:
    """(R, T, G, L) of a task (its index into TASKS or its name)."""
    name = TASKS[task_index(task)]
    return "R" in name, "T" in name, "G" in name, "L" in name


def task_index(task: int | str) -> int:
    if isinstance(task, str):
        return TASKS.index(task)
    i = int(task)
    if not 0 <= i < len(TASKS):
        raise ValueError(f"task index {i} is not in 0..{len(TASKS) - 1}")
    return i


def circ(deg: np.ndarray) -> np.ndarray:
    """Angle difference (deg) wrapped into [-180, 180)."""
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniform random rotation (Haar on SO(3)) as a unit quaternion (wxyz, w >= 0)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def _unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def rotation_angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Angle (rad) between rotations (..., 3, 3), from the quaternion (stable near 0 and pi)."""
    return np.linalg.norm(nprot.so3_log(np.swapaxes(Ra, -1, -2) @ Rb), axis=-1)


_CENTRE = np.asarray(sc.WORKSPACE_CENTRE, np.float64)


def _in_bounds(p: np.ndarray) -> bool:
    """An L target's object centre: at or above MIN_OBJECT_Z and within L_MAX_FROM_CENTRE of the workspace centre."""
    return bool(p[2] >= MIN_OBJECT_Z and np.linalg.norm(p - _CENTRE) <= L_MAX_FROM_CENTRE)


def _towards_centre(p: np.ndarray) -> np.ndarray:
    """p pulled along the line to the workspace centre just far enough to be in bounds (the centre itself is)."""
    v = p - _CENTRE
    s = 1.0
    n = np.linalg.norm(v)
    if n > L_MAX_FROM_CENTRE:
        s = L_MAX_FROM_CENTRE / n
    if v[2] * s < MIN_OBJECT_Z - _CENTRE[2]:  # below the floor bound: v[2] < 0 here
        s = (MIN_OBJECT_Z - _CENTRE[2]) / v[2]
    return _CENTRE + (1.0 - 1e-9) * s * v


@dataclass(frozen=True, eq=False)
class EpisodeSpec:
    """An episode's start and first goal: object index (into the sampler's objects), task index (into TASKS), start
    grasp and target grasp (indices into the object's library list), the wrist orientation (wxyz; the wrist sits at
    the workspace centre), the target object pose G* in the world."""

    obj: int
    task: int
    start: int
    wrist_quat: np.ndarray  # (4,)
    target: int
    G_p: np.ndarray  # (3,)
    G_R: np.ndarray  # (3, 3)


@dataclass(frozen=True, eq=False)
class _Lib:
    """One object's grasps as arrays."""

    grasps: list[Grasp]
    kind: np.ndarray  # (n,) index into grasps.TYPES
    side: np.ndarray  # (n,) end_side of the nominal axial
    axial: np.ndarray  # (n,) m, measured
    roll: np.ndarray  # (n,) deg, measured
    C_p: np.ndarray  # (n, 3)
    C_R: np.ndarray  # (n, 3, 3)
    finger_q: np.ndarray  # (n, 20)

    @property
    def n(self) -> int:
        return len(self.grasps)


def _measured(g: Grasp) -> tuple[float, float]:
    return (g.axial_meas, g.roll_meas) if g.axial_meas is not None else grasp_coords(g.family, g.object_in_wrist)


def _arrays(grasps: list[Grasp]) -> _Lib:
    n = len(grasps)
    meas = np.array([_measured(g) for g in grasps], np.float64).reshape(n, 2)
    oiw = np.array([g.object_in_wrist for g in grasps], np.float64).reshape(n, 7)
    return _Lib(
        grasps=list(grasps),
        kind=np.array([TYPES.index(g.type) for g in grasps], np.int64),
        side=end_side(np.array([g.axial for g in grasps], np.float64)).astype(np.int64),
        axial=meas[:, 0],
        roll=meas[:, 1],
        C_p=oiw[:, :3].copy(),
        C_R=nprot.quat_to_mat(oiw[:, 3:]) if n else np.zeros((0, 3, 3)),
        finger_q=np.array([g.finger_q for g in grasps], np.float64).reshape(n, len(sc.FINGER_JOINTS)),
    )


def _components(o: _Lib, rows: np.ndarray) -> dict[str, np.ndarray]:
    """The table's per-component conditions (len(rows), n) for the start grasps rows against every grasp."""
    dax = np.abs(o.axial[None, :] - o.axial[rows, None])
    daz = np.abs(circ(o.roll[None, :] - o.roll[rows, None]))
    return {
        "dax": dax,
        "side": o.side[None, :] == o.side[rows, None],
        "same_type": o.kind[None, :] == o.kind[rows, None],
        "ax_T": (dax >= T_RANGE[0] - EPS) & (dax <= T_RANGE[1] + EPS),
        "ax_G": dax <= G_AXIAL + EPS,
        "ax_same": dax <= SAME_AXIAL + EPS,
        "az_R": (daz >= R_MIN - EPS) & (daz <= R_SAMPLE[1] + EPS),
        "az_same": daz <= SAME_AZIMUTH + EPS,
    }


def _combine(c: dict[str, np.ndarray], R: bool, T: bool, G: bool) -> np.ndarray:
    m = c["side"] & (~c["same_type"] if G else c["same_type"])
    m &= c["ax_T"] if T else (c["ax_G"] if G else c["ax_same"])
    if R:
        m &= c["az_R"]
    elif not G:
        m &= c["az_same"]
    return m


_RTG = [(r, t, g) for r in (False, True) for t in (False, True) for g in (False, True) if r or t or g]


class GoalSampler:
    """Goals for the 15 tasks from a grasp library ({oid: grasps}) for the given objects (obj below is the index into
    objects). The library must be loaded with grasps.load_library(path, objects), which checks every file's split and
    object fingerprint against these objects (train and test oids overlap: a library is keyed by oid alone), or built
    for exactly these objects (tests). Draws only goals the object's library makes feasible (ruling T5-a): start() and
    target() raise ValueError where there is none, feasible() and has_target() tell beforehand. has_target() and
    reach() return read-only views of the precomputed tables."""

    def __init__(self, library: dict[int, list[Grasp]], objects: list[ObjectParams]):
        self.objects = list(objects)
        self._libs = [_arrays(library.get(p.oid, [])) for p in self.objects]
        self._has, self._reach = zip(*[self._targets(o) for o in self._libs]) if self._libs else ((), ())

    @staticmethod
    def _targets(o: _Lib) -> tuple[np.ndarray, np.ndarray]:
        """(15, n) bool, each start grasp has at least one eligible target for the task; (15, n) m, the farthest
        |d axial| among them (0 where there is none)."""
        has = {k: np.zeros(o.n, bool) for k in _RTG}
        reach = {k: np.zeros(o.n) for k in _RTG}
        for lo in range(0, o.n, _CHUNK):
            rows = np.arange(lo, min(o.n, lo + _CHUNK))
            c = _components(o, rows)
            for k in _RTG:
                m = _combine(c, *k)
                has[k][rows] = m.any(1)
                reach[k][rows] = np.where(m, c["dax"], 0.0).max(1, initial=0.0)
        out, far = np.ones((len(TASKS), o.n), bool), np.zeros((len(TASKS), o.n))  # L alone: the start itself
        for i in range(len(TASKS)):
            R, T, G, _ = flags(i)
            if R or T or G:
                out[i], far[i] = has[(R, T, G)], reach[(R, T, G)]
        out.setflags(write=False)  # callers get views: an in-place write must not corrupt the tables
        far.setflags(write=False)
        return out, far

    # -------------------------------------------------------------- queries
    def grasp(self, obj: int, i: int) -> Grasp:
        return self._libs[obj].grasps[i]

    def num_grasps(self, obj: int) -> int:
        return self._libs[obj].n

    def eligible(self, obj: int, start: int, task: int | str) -> np.ndarray:
        """Indices (sorted) of the grasps that are eligible targets of the task from the start grasp."""
        R, T, G, _ = flags(task)
        if not (R or T or G):
            return np.array([start], np.int64)
        o = self._libs[obj]
        return np.flatnonzero(_combine(_components(o, np.array([start])), R, T, G)[0])

    def has_target(self, obj: int, task: int | str) -> np.ndarray:
        """(n,) bool over the object's grasps: the task has an eligible target from that start (precomputed)."""
        return self._has[obj][task_index(task)]

    def reach(self, obj: int, task: int | str) -> np.ndarray:
        """(n,) m over the object's grasps: the farthest |d axial| among the task's eligible targets from that start
        (0 where there is none; T tasks weight their starts by it)."""
        return self._reach[obj][task_index(task)]

    def feasible(self, obj: int, task: int | str) -> bool:
        return bool(self._has[obj][task_index(task)].any())

    # -------------------------------------------------------------- draws
    def start(self, obj: int, task: int | str, rng: np.random.Generator) -> int:
        """A start grasp: a type uniformly among those with a start that has an eligible target, then a start among
        that type's: uniformly, or for a task with T with probability proportional to its reach (ruling T4P2-a: long
        slides are not starved)."""
        o, ok = self._libs[obj], self.has_target(obj, task)
        kinds = [k for k in range(len(TYPES)) if (ok & (o.kind == k)).any()]
        if not kinds:
            raise ValueError(f"task {TASKS[task_index(task)]} is infeasible for object {obj} (oid "
                             f"{self.objects[obj].oid}): no start grasp has an eligible target")  # fmt: skip
        k = kinds[int(rng.integers(len(kinds)))]
        starts = np.flatnonzero(ok & (o.kind == k))
        if flags(task)[1]:
            w = self.reach(obj, task)[starts]
            return int(rng.choice(starts, p=w / w.sum()))
        return int(starts[rng.integers(len(starts))])

    def _pick(self, obj: int, start: int, task: int | str, rng: np.random.Generator) -> tuple[int, float, float]:
        """(target, s_ax m, s_az deg): the target and the drawn offsets (NaN for an absent component). T (ruling
        T4P2-a): the direction along the axis uniformly among those with an eligible target, the offset U(1 cm,
        min(10 cm, that direction's farthest eligible target)), the targets in that direction only."""
        R, T, _, _ = flags(task)
        e = self.eligible(obj, start, task)
        if len(e) == 0:
            raise ValueError(f"task {TASKS[task_index(task)]} has no eligible target from grasp {start} of object "
                             f"{obj} (oid {self.objects[obj].oid})")  # fmt: skip
        o = self._libs[obj]
        d = np.zeros(len(e))
        s_ax = s_az = float("nan")
        if T:
            dax = o.axial[e] - o.axial[start]  # eligible: |dax| >= 1 cm, so every target has a direction
            dirs = [sg for sg in (1.0, -1.0) if (sg * dax > 0).any()]
            sg = dirs[int(rng.integers(len(dirs)))]
            keep = sg * dax > 0
            e, d, dax = e[keep], d[keep], dax[keep]
            hi = min(T_RANGE[1], float((sg * dax).max()))
            s_ax = sg * rng.uniform(T_RANGE[0], max(T_RANGE[0], hi))
            d += ((dax - s_ax) / SCORE_AXIAL) ** 2
        if R:
            s_az = (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(*R_SAMPLE)
            d += (circ(o.roll[e] - o.roll[start] - s_az) / SCORE_AZIMUTH) ** 2
        best = e[d <= d.min() + TIE]
        return int(best[rng.integers(len(best))]), s_ax, s_az

    def target(self, obj: int, start: int, task: int | str, rng: np.random.Generator) -> int:
        """The target grasp: the components' offsets drawn, a uniform draw among the eligible grasps within TIE of
        the best score."""
        return self._pick(obj, start, task, rng)[0]

    def relocate(self, G_p: np.ndarray, G_R: np.ndarray, task: int | str,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """G* from G0 = (G_p, G_R): moved and turned for a task with L, else G0 exactly (copies). The new object
        centre lies at or above MIN_OBJECT_Z and within L_MAX_FROM_CENTRE of the workspace centre."""
        G_p, G_R = np.array(G_p, np.float64), np.array(G_R, np.float64)
        if not flags(task)[3]:
            return G_p, G_R
        d = rng.uniform(*L_DIST)
        for _ in range(RELOCATE_TRIES):
            p = G_p + d * _unit_vector(rng)
            if _in_bounds(p):
                break
        else:
            p = _towards_centre(p)
        theta = np.deg2rad(rng.uniform(*L_ANGLE))
        k = _unit_vector(rng)
        return p, nprot.so3_exp(theta * k) @ G_R

    def next_goal(self, obj: int, start: int, G_p: np.ndarray, G_R: np.ndarray, task: int | str,
                  rng: np.random.Generator) -> tuple[int, np.ndarray, np.ndarray]:  # fmt: skip
        """(target, G*_p, G*_R) of a goal from the start grasp with the object at (G_p, G_R) (an episode's G0, or a
        chained goal's previous target grasp and G*)."""
        return self._next(obj, start, G_p, G_R, task, rng)[:3]

    def _next(self, obj, start, G_p, G_R, task, rng) -> tuple[int, np.ndarray, np.ndarray, float, float]:
        target, s_ax, s_az = self._pick(obj, start, task, rng)
        G_p, G_R = self.relocate(G_p, G_R, task, rng)
        return target, G_p, G_R, s_ax, s_az

    def _episode(self, obj: int, task: int | str, rng: np.random.Generator) -> tuple[EpisodeSpec, dict]:
        """episode() and what goal_report needs besides: the drawn offsets and G0."""
        task = task_index(task)
        start = self.start(obj, task, rng)
        q = random_rotation(rng)
        Rw = nprot.quat_to_mat(q)
        o = self._libs[obj]
        G0_p = _CENTRE + Rw @ o.C_p[start]
        G0_R = Rw @ o.C_R[start]
        target, G_p, G_R, s_ax, s_az = self._next(obj, start, G0_p, G0_R, task, rng)
        spec = EpisodeSpec(obj, task, start, q, target, G_p, G_R)
        return spec, {"s_ax": s_ax, "s_az": s_az, "G0_p": G0_p, "G0_R": G0_R}

    def episode(self, obj: int, task: int | str, rng: np.random.Generator) -> EpisodeSpec:
        """A new episode: a start grasp, the wrist at the workspace centre with a uniform SO(3) orientation, G0 =
        wrist o C_start, then next_goal from there."""
        return self._episode(obj, task, rng)[0]


# ------------------------------------------------------------------ the goal report
def _stats(x: np.ndarray, scale: float = 1.0) -> dict:
    x = np.asarray(x, np.float64) * scale
    if len(x) == 0:
        return {}
    return {"min": float(x.min()), "p10": float(np.percentile(x, 10)), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "max": float(x.max()), "mean": float(x.mean())}  # fmt: skip


def goal_report(sampler: GoalSampler, samples: int, rng: np.random.Generator) -> dict:
    """Realized goals per task: `samples` episodes each, the object uniform among those feasible for the task (as
    training resets draw it). Per task: the objects infeasible (oids); |d axial| (cm) and |d azimuth| (deg) between
    the start and target grasps (measured coordinates); the type-change and same-end shares; the object-to-hand
    rotation (deg) and the finger change (deg, mean |dq| over the 20 joints, T4-h) between them; the object's shift in
    the hand (cm). T tasks: the drawn offset against the realized one (shortfall, cm; short_1cm, the share landing
    more than 1 cm short of the drawn offset), the share of realized |d axial| >= 5 cm (U(1, 10) cm: 0.56). R tasks:
    the drawn offset and shortfall in deg (short_15deg: more than 15 deg short). L tasks: G*'s distance (m) and angle (deg)
    from G0 and its lowest z. G tasks: rotation and finger change binned by the pair's |roll difference|
    (grasps.ROLL_BINS)."""
    out: dict = {"samples": samples, "objects": len(sampler.objects), "tasks": {}}
    for ti, name in enumerate(TASKS):
        R, T, G, L = flags(ti)
        feas = [sampler.feasible(i, ti) for i in range(len(sampler.objects))]
        ok = [i for i, f in enumerate(feas) if f]
        rec: dict = {"feasible": len(ok), "infeasible": [o.oid for o, f in zip(sampler.objects, feas) if not f]}
        out["tasks"][name] = rec
        if not ok:
            continue
        cols = {k: [] for k in ("dax", "daz", "type_change", "same_end", "rot", "finger", "shift", "s_ax", "s_az",
                                "dist", "angle", "z")}  # fmt: skip
        for _ in range(samples):
            obj = ok[int(rng.integers(len(ok)))]
            spec, info = sampler._episode(obj, ti, rng)
            o, s, t = sampler._libs[obj], spec.start, spec.target
            cols["dax"].append(o.axial[t] - o.axial[s])
            cols["daz"].append(circ(o.roll[t] - o.roll[s]))
            cols["type_change"].append(o.kind[t] != o.kind[s])
            cols["same_end"].append(o.side[t] == o.side[s])
            cols["rot"].append(rotation_angle(o.C_R[s], o.C_R[t]))
            cols["finger"].append(np.abs(o.finger_q[t] - o.finger_q[s]).mean())
            cols["shift"].append(np.linalg.norm(o.C_p[t] - o.C_p[s]))
            cols["s_ax"].append(info["s_ax"])
            cols["s_az"].append(info["s_az"])
            cols["dist"].append(np.linalg.norm(spec.G_p - info["G0_p"]))
            cols["angle"].append(rotation_angle(info["G0_R"], spec.G_R))
            cols["z"].append(spec.G_p[2])
        c = {k: np.array(v, np.float64) for k, v in cols.items()}
        rec.update(axial_cm=_stats(np.abs(c["dax"]), 100.0), azimuth_deg=_stats(np.abs(c["daz"])),
                   type_change=float(c["type_change"].mean()), same_end=float(c["same_end"].mean()),
                   rotation_deg=_stats(np.degrees(c["rot"])), finger_deg=_stats(np.degrees(c["finger"])),
                   shift_cm=_stats(c["shift"], 100.0))  # fmt: skip
        if T:
            short = np.abs(c["s_ax"]) - np.abs(c["dax"])
            rec["T"] = {"offset_cm": _stats(np.abs(c["s_ax"]), 100.0), "shortfall_cm": _stats(short, 100.0),
                        "short_1cm": float((short > SCORE_AXIAL + EPS).mean()),
                        "at_least_5cm": float((np.abs(c["dax"]) >= 0.05 - EPS).mean())}  # fmt: skip
        if R:
            short = np.abs(c["s_az"]) - np.abs(c["daz"])
            rec["R"] = {"offset_deg": _stats(np.abs(c["s_az"])), "shortfall_deg": _stats(short),
                        "short_15deg": float((short > SCORE_AZIMUTH + EPS).mean())}  # fmt: skip
        if L:
            rec["L"] = {"distance_m": _stats(c["dist"]), "angle_deg": _stats(np.degrees(c["angle"])),
                        "z_min": float(c["z"].min())}  # fmt: skip
        if G:
            droll = np.abs(c["daz"])
            bins = {}
            for lo, hi in ROLL_BINS:
                sel = (droll >= lo) & ((droll < hi) if hi < 180.0 else (droll <= hi))
                bins[f"{lo:.0f}-{hi:.0f}"] = {"goals": int(sel.sum()),
                                              "rotation_mean": float(np.degrees(c["rot"][sel]).mean())
                                              if sel.any() else None}  # fmt: skip
            rec["G_by_roll_difference"] = bins
    return out


def _fmt(s: dict, keys=("min", "median", "max")) -> str:
    return "/".join(f"{s[k]:.1f}" for k in keys) if s else "-"


def format_report(rep: dict) -> str:
    """The goal report as a table."""
    lines = [f"goal report: {rep['samples']} goals per task, {rep['objects']} objects",
             f"{'task':5} {'feas':>5} {'|dax| cm min/med/max':>21} {'|daz| deg min/med/max':>22} {'G%':>4} "
             f"{'rot deg mean/max':>17} {'finger mean/max':>16} {'T short cm / >1cm':>20} "
             f"{'L m mean/max, deg mean/max, zmin':>34}"]  # fmt: skip
    for name, r in rep["tasks"].items():
        if "axial_cm" not in r:
            lines.append(f"{name:5} {r['feasible']:5d}  (no feasible object)")
            continue
        t = f"{r['T']['shortfall_cm']['mean']:.2f} / {100 * r['T']['short_1cm']:.0f}%" if "T" in r else "-"
        L = r.get("L")
        lt = (f"{L['distance_m']['mean']:.2f}/{L['distance_m']['max']:.2f}, {L['angle_deg']['mean']:.0f}/"
              f"{L['angle_deg']['max']:.0f}, {L['z_min']:.2f}") if L else "-"  # fmt: skip
        lines.append(f"{name:5} {r['feasible']:5d} {_fmt(r['axial_cm']):>21} {_fmt(r['azimuth_deg']):>22} "
                     f"{100 * r['type_change']:4.0f} {_fmt(r['rotation_deg'], ('mean', 'max')):>17} "
                     f"{_fmt(r['finger_deg'], ('mean', 'max')):>16} {t:>20} {lt:>34}")  # fmt: skip
    lines.append(
        "T goals, realized |d axial| cm min / median / p90 / max (U(1, 10): 1 / 5.5 / 9.1 / 10), drawn offset "
        "median, > 1 cm short, >= 5 cm (U(1, 10): 56 %)"
    )
    for name, r in rep["tasks"].items():
        if "T" in r:
            t = r["T"]
            lines.append(
                f"  {name:5} {_fmt(r['axial_cm'], ('min', 'median', 'p90', 'max'))}  "
                f"{t['offset_cm']['median']:.1f}  {100 * t['short_1cm']:.0f} %  {100 * t['at_least_5cm']:.0f} %"
            )
    lines.append("G goals by |roll difference| (deg): goals, rotation mean")
    for name, r in rep["tasks"].items():
        if "G_by_roll_difference" in r:
            b = r["G_by_roll_difference"]
            lines.append(f"  {name:5} " + "  ".join(
                f"{k}: {v['goals']}, {v['rotation_mean']:.1f}" if v["rotation_mean"] is not None else f"{k}: 0"
                for k, v in b.items()))  # fmt: skip
    lines.append("infeasible objects (oids) per task:")
    for name, r in rep["tasks"].items():
        if r["infeasible"]:
            lines.append(f"  {name:5} {len(r['infeasible'])}: {r['infeasible']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="DexGO goal report: realized goal ranges per task from a grasp library")
    p.add_argument("--library", required=True, help="library root (one directory per split, as dexgo_grasps writes)")
    p.add_argument("--split", default="train", choices=("train", "test"))
    p.add_argument("--samples", type=int, default=200, help="goals per task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None, help="also write the report as JSON here")
    a = p.parse_args(argv)
    objects = train_objects() if a.split == "train" else test_objects()
    library = load_library(Path(a.library) / a.split, objects)
    sampler = GoalSampler(library, objects)
    rep = goal_report(sampler, a.samples, np.random.default_rng(a.seed))
    print(format_report(rep))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
