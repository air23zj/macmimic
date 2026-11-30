"""DexGO's goals (supermimic_mlx.dex.dexgo.goals): the 15 task names and the evaluation groups, the eligibility table
per component and in combination (against a brute force), the realized T / R / G / L ranges, G's uniform partner (ruling
T4-d), relocation, the start's end side kept (Review Focus 3), the uniform start orientation, feasibility on a one-type
library (ruling T5-a), seeding, a written library read back, and draws on the real library where it is present."""

import dataclasses
import functools
import shutil
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from supermimic_mlx import nprot
from supermimic_mlx.dex.dexgo import goals as GO
from supermimic_mlx.dex.dexgo import grasps
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo.objects import ObjectParams, train_objects
from tests.dexgo_helpers import grid_library, write_library

ROD = ObjectParams(oid=7, split="train", section="round", length=0.30, width=0.04, thickness=0.04, taper=1.0,
                   bulge=1.0, mass=0.2, friction=0.8, com_frac=0.5)  # fmt: skip
CENTRE = np.array(sc.WORKSPACE_CENTRE)
REAL = Path(__file__).resolve().parents[1] / "data" / "dexgo" / "grasps" / "train"
TOL = 1e-6
REAL_OIDS = (3, 9, 13, 16, 33, 36, 116)  # two long objects and five thin ones (few grasps of a type)


@functools.lru_cache(maxsize=None)
def _lib(families=("pinch_across", "envelop_wrap")):
    return grid_library([ROD], families=families)


@functools.lru_cache(maxsize=None)
def _sampler(families=("pinch_across", "envelop_wrap")):
    return GO.GoalSampler(_lib(families), [ROD])


def _coords(s: GO.GoalSampler, obj: int, idx) -> tuple[np.ndarray, ...]:
    """(type, end side of the nominal axial, measured axial, measured roll) of grasps idx (arrays)."""
    gs = [s.grasp(obj, int(i)) for i in np.atleast_1d(idx)]
    return (np.array([g.type for g in gs]), grasps.end_side([g.axial for g in gs]),
            np.array([g.axial_meas for g in gs]), np.array([g.roll_meas for g in gs]))  # fmt: skip


def _deltas(s, obj, a, b):
    """(type change, same end, |d axial|, |d roll| deg) from grasp a to grasps b (arrays; scalars for a scalar b)."""
    ta, ea, xa, ra = _coords(s, obj, a)
    tb, eb, xb, rb = _coords(s, obj, b)
    out = (ta != tb, ea == eb, np.abs(xb - xa), np.abs((rb - ra + 180.0) % 360.0 - 180.0))
    return tuple(x[0] for x in out) if np.ndim(b) == 0 else out


def _table_holds(task: str, type_change, same_end, dax, daz):
    """The eligibility table, written out per component (scalars or arrays)."""
    R, T, G = "R" in task, "T" in task, "G" in task
    ok = same_end & (type_change == G)
    ok = ok & (((dax >= 0.01 - TOL) & (dax <= 0.10 + TOL)) if T else (dax <= (0.03 if G else 0.01) + TOL))
    if R:
        ok = ok & (daz >= 15.0 - TOL) & (daz <= 150.0 + TOL)
    elif not G:
        ok = ok & (daz <= 15.0 + TOL)
    return ok


def _find(s, obj, type_, axial, azimuth):
    for i in range(s.num_grasps(obj)):
        g = s.grasp(obj, i)
        if g.type == type_ and abs(g.axial - axial) < 1e-9 and abs(g.azimuth - azimuth) < 1e-9:
            return i
    raise LookupError((type_, axial, azimuth))


def _draws(s, obj, task, n, seed):
    rng = np.random.default_rng(seed)
    return [s.episode(obj, task, rng) for _ in range(n)]


# ------------------------------------------------------------------ names
def test_task_sets():
    subsets = tuple("".join(c) for k in range(1, 5) for c in combinations("RTGL", k))
    assert GO.TASKS == subsets and len(GO.TASKS) == 15
    assert all("L" in t for t in GO.EVAL_TYPES) and set(GO.EVAL_TYPES) <= set(GO.TASKS)
    assert GO.GROUPS == {"same_type": ("TL", "RL", "RTL"), "type_change": ("GL", "TGL", "RGL"), "full": ("RTGL",)}
    assert sorted(t for g in GO.GROUPS.values() for t in g) == sorted(GO.EVAL_TYPES)
    assert [GO.flags(t) for t in ("R", "TL", "RTGL")] == [(True, False, False, False), (False, True, False, True),
                                                          (True, True, True, True)]  # fmt: skip


# ------------------------------------------------------------------ single components
def test_single_ranges():
    s = _sampler()
    signed = lambda e, k: _coords(s, 0, e.target)[k][0] - _coords(s, 0, e.start)[k][0]  # noqa: E731
    specs = _draws(s, 0, "T", 2000, 1)
    T = [_deltas(s, 0, e.start, e.target) for e in specs]
    assert all(not tc and se and 0.01 - TOL <= dax <= 0.10 + TOL and daz <= 15 + TOL for tc, se, dax, daz in T)
    dax = np.array([d[2] for d in T])
    assert (dax < 0.05).mean() >= 0.2 and (dax > 0.05).mean() >= 0.2
    assert 0.35 <= np.mean([signed(e, 2) > 0 for e in specs]) <= 0.65  # +- offsets: along the axis both ways

    specs = _draws(s, 0, "R", 2000, 2)
    R = [_deltas(s, 0, e.start, e.target) for e in specs]
    assert all(not tc and se and dax <= 0.01 + TOL and 15 - TOL <= daz <= 150 + TOL for tc, se, dax, daz in R)
    daz = np.array([d[3] for d in R])
    assert ((daz >= 15) & (daz <= 60)).any() and ((daz >= 105) & (daz <= 150)).any()
    assert 0.35 <= np.mean([GO.circ(signed(e, 3)) > 0 for e in specs]) <= 0.65  # and round it both ways

    G = [_deltas(s, 0, e.start, e.target) for e in _draws(s, 0, "G", 2000, 3)]
    assert all(tc and se and dax <= 0.03 + TOL for tc, se, dax, _ in G)
    assert max(d[3] for d in G) > 150  # any azimuth: the roll change reaches 180 deg

    assert all(e.target == e.start for e in _draws(s, 0, "L", 2000, 4))


def test_g_partner_is_random():
    s = _sampler()
    start = _find(s, 0, "pinch", 0.05, 0.0)
    elig = s.eligible(0, start, "G")
    rng = np.random.default_rng(5)
    n = 3000
    counts = Counter(s.target(0, start, "G", rng) for _ in range(n))
    assert set(counts) == set(elig.tolist())  # every eligible partner, nothing else
    assert max(counts.values()) <= 3 * n / len(elig)
    C_R = lambda i: nprot.quat_to_mat(s.grasp(0, i).object_in_wrist[3:])  # noqa: E731
    rot = [GO.rotation_angle(C_R(start), C_R(int(i))) for i in elig]
    nearest = int(elig[int(np.argmin(rot))])
    assert counts[nearest] <= 3 * n / len(elig)


def test_t_direction_and_offset():
    """Ruling T4P2-a (i, ii): T's direction is drawn among those with an eligible target only (never the other way's
    nearest target), its offset is U(1 cm, min(10 cm, that way's farthest target)) and the target is the one nearest
    to it; alone or with R or G."""
    s, rng = _sampler(), np.random.default_rng(16)
    for task in ("T", "RT", "TG"):
        start = _find(s, 0, "pinch", 0.0, 0.0)  # at the centre: the start's end side lies all one way
        draws = [s._pick(0, start, task, rng) for _ in range(1000 if task == "T" else 200)]
        dax = np.array([s.grasp(0, t).axial_meas for t, _, _ in draws]) - s.grasp(0, start).axial_meas
        s_ax = np.array([x for _, x, _ in draws])
        assert (dax > 0).all() and (s_ax >= 0.01 - TOL).all() and (s_ax <= 0.10 + TOL).all(), task
        assert np.abs(dax - s_ax).max() <= 0.0075, task  # the grid's nearest, within the score's tie margin
        if task == "T":  # realized U(1, 10) cm
            assert 0.045 <= np.median(dax) <= 0.065 and np.percentile(dax, 90) >= 0.085
    end = _find(s, 0, "pinch", 0.14, 0.0)
    assert all(s.grasp(0, s.target(0, end, "T", rng)).axial_meas < 0.14 for _ in range(200))
    mid = _find(s, 0, "pinch", 0.10, 0.0)  # 4 cm to its side's end, 10 cm back towards the centre
    draws = [s._pick(0, mid, "T", rng) for _ in range(1000)]
    up = np.array([x > 0 for _, x, _ in draws])
    assert 0.4 <= up.mean() <= 0.6
    assert max(x for _, x, _ in draws if x > 0) <= 0.04 + TOL and min(x for _, x, _ in draws) < -0.08
    # with R, only the targets the drawn way are scored: an azimuth match the other way cannot pull the slide back
    pick = [g for g in _lib()[ROD.oid] if g.type == "pinch" and (g.axial, g.azimuth) in ((0.05, 0.0), (0.07, 30.0),
                                                                                         (0.03, 150.0))]  # fmt: skip
    s3, st = GO.GoalSampler({ROD.oid: pick}, [ROD]), [g.axial for g in pick].index(0.05)
    draws = [s3._pick(0, st, "RT", rng) for _ in range(400)]
    assert all(np.sign(pick[t].axial - 0.05) == np.sign(x) for t, x, _ in draws)
    assert 0.3 <= np.mean([x > 0 for _, x, _ in draws]) <= 0.7


def test_t_start_weighted_by_reach():
    """Ruling T4P2-a (iii): a T task's start is drawn with probability proportional to its reach, the farthest eligible
    target (brute force here); other tasks draw starts uniformly."""
    short = dataclasses.replace(ROD, oid=8, length=0.12)  # pinch points 0, +-1 .. +-5 cm: reaches 2-5 cm
    s = GO.GoalSampler(grid_library([short], families=("pinch_across",), az_step=120.0), [short])
    n = s.num_grasps(0)
    reach = np.array([max([d for d, ok in zip(_deltas(s, 0, i, np.arange(n))[2],
                                              _table_holds("T", *_deltas(s, 0, i, np.arange(n)))) if ok] or [0.0])
                      for i in range(n)])  # fmt: skip
    np.testing.assert_array_equal(s.reach(0, "T"), reach)
    assert reach.min() == pytest.approx(0.02) and reach.max() == pytest.approx(0.05)
    rng = np.random.default_rng(17)
    k = 30000
    freq = np.bincount([s.start(0, "T", rng) for _ in range(k)], minlength=n) / k
    assert np.abs(freq / (reach / reach.sum()) - 1.0).max() <= 0.15
    freq = np.bincount([s.start(0, "R", rng) for _ in range(k)], minlength=n) / k
    assert np.abs(freq * n - 1.0).max() <= 0.15


# ------------------------------------------------------------------ combinations and the table
def test_combinations():
    s = _sampler()
    for task in GO.TASKS:
        specs = _draws(s, 0, task, 300 if len(task) > 1 else 50, 10 + GO.TASKS.index(task))
        for e in specs:
            assert _table_holds(task, *_deltas(s, 0, e.start, e.target)) or task == "L"
            g = s.grasp(0, e.start)
            Rw = nprot.quat_to_mat(e.wrist_quat)
            G0_p, G0_R = CENTRE + Rw @ g.object_in_wrist[:3], Rw @ nprot.quat_to_mat(g.object_in_wrist[3:])
            moved = np.linalg.norm(e.G_p - G0_p) > 1e-9 or GO.rotation_angle(G0_R, e.G_R) > 1e-9
            if "L" in task:
                assert moved
            else:
                np.testing.assert_allclose(e.G_p, G0_p, atol=1e-12)
                np.testing.assert_allclose(e.G_R, G0_R, atol=1e-12)
    # the sampler's eligible sets are exactly the table's, for every task, from a spread of starts
    n = s.num_grasps(0)
    for start in range(0, n, 97):
        d = _deltas(s, 0, start, np.arange(n))
        for task in GO.TASKS:
            want = np.flatnonzero(_table_holds(task, *d)).tolist() if task != "L" else [start]
            assert s.eligible(0, start, task).tolist() == want, (task, start)
            assert s.has_target(0, task)[start] == bool(want)
            if task != "L":
                assert s.reach(0, task)[start] == (d[2][want].max() if want else 0.0)


def test_relocation():
    s, rng = _sampler(), np.random.default_rng(6)
    G0_p, G0_R = np.array([0.05, -0.02, 0.6]), nprot.quat_to_mat(GO.random_rotation(rng))
    dist, ang, z = [], [], []
    for _ in range(4000):
        p, R = s.relocate(G0_p, G0_R, "L", rng)
        assert np.linalg.norm(p - CENTRE) <= GO.L_MAX_FROM_CENTRE
        dist.append(np.linalg.norm(p - G0_p))
        ang.append(np.degrees(GO.rotation_angle(G0_R, R)))
        z.append(p[2])
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    dist, ang, z = map(np.array, (dist, ang, z))
    assert dist.max() <= 0.6 + 1e-12 and ang.max() <= 120 + 1e-6
    assert abs(dist.mean() - 0.30) <= 0.02 and abs(ang.mean() - 60) <= 3
    assert z.min() >= GO.MIN_OBJECT_Z
    # from outside the bounds every direction may fail: after 100 tries the point is pulled towards the centre
    for far in ([0.0, 0.0, -1.0], [3.0, 0.0, 1.0], [0.0, 0.9, 0.2]):
        p, _ = s.relocate(np.array(far), G0_R, "TL", rng)
        assert p[2] >= GO.MIN_OBJECT_Z and np.linalg.norm(p - CENTRE) <= GO.L_MAX_FROM_CENTRE, far
    for task in GO.TASKS:
        if "L" not in task:
            p, R = s.relocate(G0_p, G0_R, task, rng)
            assert p.tobytes() == G0_p.tobytes() and R.tobytes() == G0_R.tobytes()


def test_chained_relocation_bounded():
    """Ruling T4P2-e: 40 chained L goals from the centre (each from the previous G*) stay within 0.8 m of the
    workspace centre and above z 0.35 m, the step still U(0, 0.6) m, the walk not collapsed onto the centre."""
    s, rng = _sampler(), np.random.default_rng(18)
    steps, far = [], []
    for _ in range(100):
        e = s.episode(0, "L", rng)
        p, R = e.G_p, e.G_R
        for _ in range(40):
            q, R = s.relocate(p, R, "L", rng)
            assert q[2] >= GO.MIN_OBJECT_Z and np.linalg.norm(q - CENTRE) <= GO.L_MAX_FROM_CENTRE
            steps.append(np.linalg.norm(q - p))
            far.append(np.linalg.norm(q - CENTRE))
            p = q
    assert abs(np.mean(steps) - 0.30) <= 0.02 and max(steps) <= 0.6 + 1e-12
    assert np.percentile(far, 90) > 0.6


def test_tables_read_only():
    """has_target() and reach() hand out views of the precomputed tables: an in-place write raises."""
    s = _sampler()
    ok, r = s.has_target(0, "T"), s.reach(0, "T")
    with pytest.raises(ValueError):
        ok &= False
    with pytest.raises(ValueError):
        r[0] = 1.0
    assert s.has_target(0, "T").any() and s.reach(0, "T").max() > 0


def test_same_end_side():
    """Review Focus 3: no T, R or G target across the object's centre (an end-over-end flip)."""
    s, rng = _sampler(), np.random.default_rng(7)
    for type_ in grasps.TYPES:
        for axial in (0.0, 0.01, -0.01):
            for azimuth in (0.0, 90.0):
                start = _find(s, 0, type_, axial, azimuth)
                side = grasps.end_side(axial)
                for task in GO.TASKS:
                    elig = s.eligible(0, start, task)
                    assert len(elig) > 0, (type_, axial, task)
                    assert all(grasps.end_side(s.grasp(0, int(i)).axial) == side for i in elig)
                    for _ in range(20):
                        t = s.target(0, start, task, rng)
                        assert grasps.end_side(s.grasp(0, t).axial) == side
    # the grasps across the centre are in the library (so the check above is not vacuous) and within the base range
    start = _find(s, 0, "pinch", 0.0, 0.0)
    across = _find(s, 0, "pinch", -0.01, 0.0)
    assert across not in s.eligible(0, start, "T") and across not in s.eligible(0, start, "R")


def test_start_orientation_uniform():
    s, rng = _sampler(), np.random.default_rng(8)
    Rs = []
    for _ in range(4000):
        e = s.episode(0, "T", rng)  # no L: G* = G0 = wrist o C_start
        Rw = nprot.quat_to_mat(e.wrist_quat)
        g = s.grasp(0, e.start)
        np.testing.assert_allclose(e.G_p - Rw @ g.object_in_wrist[:3], CENTRE, atol=1e-12)  # wrist at the centre
        Rs.append(Rw)
    Rs = np.array(Rs)
    assert np.abs(Rs.mean(0)).max() < 0.05
    assert abs((Rs[:, 2, 2] ** 2).mean() - 1 / 3) <= 0.02


def test_feasibility():
    lib = _lib(("envelop_wrap",))
    s = GO.GoalSampler(lib, [ROD])
    rng = np.random.default_rng(9)
    for task in GO.TASKS:
        if "G" in task:
            assert not s.feasible(0, task) and not s.has_target(0, task).any()
            with pytest.raises(ValueError):
                s.start(0, task, rng)
            with pytest.raises(ValueError):
                s.target(0, 0, task, rng)
        else:
            assert s.feasible(0, task)
            e = s.episode(0, task, rng)
            assert s.grasp(0, e.target).type == "envelop"
    # an object without grasps: nothing feasible, nothing raised at construction
    empty = GO.GoalSampler({}, [ROD])
    assert not any(empty.feasible(0, t) for t in GO.TASKS)
    # a lone grasp: only L (keep it) is feasible
    lone = GO.GoalSampler({ROD.oid: [lib[ROD.oid][0]]}, [ROD])
    assert lone.feasible(0, "L") and not lone.feasible(0, "T") and not lone.feasible(0, "R")


def test_seeded():
    s = _sampler()
    a = [s.episode(0, t, np.random.default_rng([11, i])) for i, t in enumerate(GO.TASKS)]
    b = [s.episode(0, t, np.random.default_rng([11, i])) for i, t in enumerate(GO.TASKS)]
    for x, y in zip(a, b):
        assert (x.obj, x.task, x.start, x.target) == (y.obj, y.task, y.start, y.target)
        for f in ("wrist_quat", "G_p", "G_R"):
            assert getattr(x, f).tobytes() == getattr(y, f).tobytes()
    c = [s.episode(0, t, np.random.default_rng([12, i])) for i, t in enumerate(GO.TASKS)]
    assert any(x.start != z.start or x.target != z.target for x, z in zip(a, c))


def test_next_goal_chains():
    """A chained goal starts from the previous target grasp and G*: without L the object stays at G* exactly."""
    s, rng = _sampler(), np.random.default_rng(13)
    e = s.episode(0, "RTGL", rng)
    t, p, R = s.next_goal(0, e.target, e.G_p, e.G_R, "TG", rng)
    assert _table_holds("TG", *_deltas(s, 0, e.target, t))
    assert p.tobytes() == e.G_p.tobytes() and R.tobytes() == e.G_R.tobytes()


def test_written_library_round_trip(tmp_path):
    objs = train_objects()[:2]
    lib = grid_library(objs, step=0.02, az_step=45.0)
    path = write_library(tmp_path, "train", lib)
    back = grasps.load_library(path, train_objects())
    s = GO.GoalSampler(back, objs)
    for obj, o in enumerate(objs):
        assert s.num_grasps(obj) == len(lib[o.oid])
        g, h = s.grasp(obj, 3), lib[o.oid][3]
        assert (g.axial_meas, g.roll_meas) == (h.axial_meas, h.roll_meas)
        axial, roll = grasps.grasp_coords(g.family, g.object_in_wrist)  # the pose measures the grid values
        assert abs(axial - g.axial) < 1e-9 and abs(GO.circ(roll - g.azimuth)) < 1e-9
        np.testing.assert_array_equal(g.finger_cmd, g.finger_q + 0.05)


def test_goal_report():
    rep = GO.goal_report(_sampler(), 50, np.random.default_rng(14))
    assert set(rep["tasks"]) == set(GO.TASKS)
    for name, r in rep["tasks"].items():
        assert r["feasible"] == 1 and r["same_end"] == 1.0
        assert r["type_change"] == (1.0 if "G" in name else 0.0)
    assert rep["tasks"]["L"]["axial_cm"]["max"] == 0.0 and "L" in rep["tasks"]["RTGL"]
    assert all(r["T"]["short_1cm"] == 0.0 for name, r in rep["tasks"].items() if "T" in name)
    assert sum(b["goals"] for b in rep["tasks"]["G"]["G_by_roll_difference"].values()) == 50
    assert "RTGL" in GO.format_report(rep)


@pytest.mark.skipif(not REAL.exists(), reason="the DexGO grasp library (data/dexgo/grasps) is not generated")
def test_real_library_draws(tmp_path):
    """The real library, read-only (a few objects copied out, thin ones among them; loading all 123 takes ~13 s):
    every feasible (object, task) pair draws goals that meet the table on the measured coordinates, an infeasible one
    raises ValueError, L is always feasible."""
    for oid in REAL_OIDS:
        shutil.copy(REAL / f"{oid:03d}.npz", tmp_path)
    objs = train_objects()
    sel = [objs[oid] for oid in REAL_OIDS]
    s = GO.GoalSampler(grasps.load_library(tmp_path, objs), sel)
    rng = np.random.default_rng(15)
    for task in GO.TASKS:
        for obj in range(len(sel)):
            if not s.feasible(obj, task):
                assert task != "L"
                with pytest.raises(ValueError):
                    s.episode(obj, task, rng)
                continue
            for _ in range(20):
                e = s.episode(obj, task, rng)
                if task == "L":
                    assert e.target == e.start
                else:
                    assert _table_holds(task, *_deltas(s, obj, e.start, e.target)), (task, sel[obj].oid)
                assert e.G_p[2] >= GO.MIN_OBJECT_Z
