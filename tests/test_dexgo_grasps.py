"""DexGO grasp sampler (supermimic_mlx.dex.dexgo.grasps): the candidate grid and placement, the physics check (a centred
enveloping grasp held and the open hand not; an end-heavy object pinched towards its far end rejected because it slips
in the shake, a light rod pinched at its centre accepted), the library files and the pinch / envelop pair statistics."""

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest

from supermimic_mlx import nprot
from supermimic_mlx.dex.dexgo import env as E
from supermimic_mlx.dex.dexgo import grasps as G
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo.objects import ObjectParams, train_objects

LIGHT = ObjectParams(0, "test", "round", 0.16, 0.035, 0.035, 1.0, 1.0, 0.15, 0.8, 0.5)
HEX = ObjectParams(1, "test", "hex", 0.14, 0.035, 0.035, 1.0, 1.0, 0.15, 0.8, 0.5)
HEAVY = ObjectParams(2, "test", "round", 0.30, 0.035, 0.035, 1.0, 1.0, 0.30, 0.8, 0.75)  # CoM 7.5 cm towards +z
ROD20 = ObjectParams(3, "test", "square", 0.20, 0.04, 0.04, 1.0, 1.0, 0.20, 0.7, 0.5)
TRAIN1 = train_objects()[1]  # square 30.6 cm, 0.26 kg, CoM 0.68
PALM = list(sc.SENSOR_BODIES).index("palm")
CHECK_PHYSICS = {"cone": G.CHECK_CONE, "noslip_iterations": G.CHECK_NOSLIP_ITERATIONS}  # the library's (run_check's)


def _at(p, family, axial, azimuths=None):
    c = [x for x in G.candidates(p, family) if abs(x.axial - axial) < 1e-9]
    return c if azimuths is None else [x for x in c if x.azimuth in azimuths]


def _reset(env, i, cands, shift=None):
    k = len(cands)
    oiw = np.stack([c.object_in_wrist for c in cands])
    if shift is not None:
        oiw[:, :3] += shift
    env.reset(np.arange(k), np.full(k, i), np.broadcast_to(sc.WORKSPACE_CENTRE, (k, 3)),
              np.broadcast_to(G.WRIST_QUAT, (k, 4)), np.stack([G.PRESHAPES[c.family].open for c in cands]), oiw)  # fmt: skip
    return env.state()["contact"][:k]


def test_candidate_grid():
    """A 20 cm object: grasp points every 1 cm from the centre, enveloping none within 2 cm of an end, pinch_across
    none within 1 cm; 24 azimuths each; tilts within 5 deg about hand x and z; the long
    axis along the family's hand axis; seeded; enveloping placements 2 mm clear of the palm (no palm contact at the
    reset, but contact once the object is moved 4 mm towards it)."""
    expect = {"pinch_across": np.arange(-9, 10), "envelop_wrap": np.arange(-8, 9), "envelop_side": np.arange(-8, 9)}
    assert set(G.PRESHAPES) == set(expect)
    for fam, k in expect.items():
        c = G.candidates(ROD20, fam)
        assert len(c) == 24 * len(k), fam
        assert np.allclose(sorted({x.axial for x in c}), k * 0.01), fam
        assert sorted({x.azimuth for x in c}) == list(np.arange(0.0, 360.0, 15.0))
        tilt = np.stack([x.tilt for x in c])
        assert np.all(np.abs(tilt) <= np.deg2rad(5.0) + 1e-12) and np.all(tilt[:, 1] == 0.0)
        assert len({tuple(t) for t in tilt}) == len(c)  # drawn per candidate
        R = nprot.quat_to_mat(np.stack([x.object_in_wrist[3:] for x in c]))
        cos = np.abs(np.einsum("nij,j->ni", R, [0, 0, 1.0]) @ G.PRESHAPES[fam].axis)
        assert np.all(cos >= np.cos(np.deg2rad(7.1))), fam  # two 5 deg tilts
        again = G.candidates(ROD20, fam)
        assert all(np.array_equal(a.object_in_wrist, b.object_in_wrist) for a, b in zip(c, again))
        other = G.candidates(ROD20, fam, seed=1)
        assert not np.array_equal(np.stack([x.tilt for x in other]), tilt)
    envelop = (G.candidates(ROD20, "envelop_wrap") + G.candidates(ROD20, "envelop_side"))[::13][:64]
    assert max(abs(x.axial) for x in envelop) <= 0.5 * ROD20.length - 0.02 + 1e-9
    env = E.DexGoEnv(64, [ROD20], seed=0, nthread=1, randomize=False)
    assert not _reset(env, 0, envelop)[:, PALM].any()
    n = G._palm_face()[0]
    assert _reset(env, 0, envelop, shift=-0.004 * n)[:, PALM].all()


def test_check_accepts_and_rejects():
    """A centred enveloping grasp of a light round rod is accepted at four azimuths (the object stays within 1 cm / 10
    deg and the palm and >= 3 fingers touch it); the same candidates with the fingers left open are rejected. The check
    refuses an env without the library's physics: the training scene's elliptic cone, or noslip (it runs with the
    pyramidal cone and without noslip, CHECK_CONE / CHECK_NOSLIP_ITERATIONS)."""
    cands = _at(LIGHT, "envelop_wrap", 0.0, (0.0, 90.0, 180.0, 270.0))
    for physics in ({}, {"cone": G.CHECK_CONE, "noslip_iterations": 5}):
        with pytest.raises(ValueError, match="library's physics"):
            G.run_check(E.DexGoEnv(1, [LIGHT], seed=0, nthread=1, randomize=False, **physics), LIGHT, cands[:1])
    env = E.DexGoEnv(4, [LIGHT], seed=0, nthread=1, randomize=False, **CHECK_PHYSICS)
    r = G.run_check(env, LIGHT, cands)
    assert r["accepted"].all(), (r["max_disp"], np.degrees(r["max_rot"]))
    assert np.all(r["max_disp"] <= G.POS_TOL) and np.all(r["max_rot"] <= G.ROT_TOL)
    grasps = G.check(env, LIGHT, cands)
    assert len(grasps) == 4 and all(g.type == "envelop" and g.family == "envelop_wrap" for g in grasps)
    for g in grasps:
        assert g.object_in_wrist.shape == (7,) and g.finger_q.shape == (20,) and g.finger_cmd.shape == (20,)
        assert abs(np.linalg.norm(g.object_in_wrist[3:]) - 1.0) < 1e-9
    open_hand = dataclasses.replace(
        G.PRESHAPES["envelop_wrap"], name="open_hand", closed=G.PRESHAPES["envelop_wrap"].open
    )
    G.PRESHAPES["open_hand"] = open_hand
    try:
        r = G.run_check(env, LIGHT, [dataclasses.replace(c, family="open_hand") for c in cands])
    finally:
        del G.PRESHAPES["open_hand"]
    assert not r["accepted"].any()
    assert np.all(r["max_disp"] > 0.1)  # it fell


def _rule(r):
    """The documented acceptance (ruling T4-i) from run_check's measurements."""
    return ((r["settle_disp"] <= G.SETTLE_POS_TOL) & (r["settle_rot"] <= G.SETTLE_ROT_TOL) & (r["shake_disp"] <= G.POS_TOL)
            & (r["shake_rot"] <= G.ROT_TOL) & r["rule_grasp"] & r["rule_end"])  # fmt: skip


def test_end_heavy_pinch():
    """Review Focus 1: a 30 cm, 0.30 kg rod with its CoM at 0.75 of its length. Pinched across 10.5 cm from its CoM
    (axial -0.03) it swings towards hanging as soon as it is released: the settle bound (2 cm / 20 deg from the release
    pose) rejects every azimuth, though some of these settled poses still pass the contact rule; pinches 17.5 and 24 cm
    from its CoM are rejected too. Train object 1 (30.6 cm, CoM 0.68) pinched at -0.03, azimuth 120 (accepted when only
    the shake counted) turns 30+ deg in its settle and the settle bound rejects it. A light hexagonal rod pinched at its
    centre on its flats is accepted (the check does not reject every pinch)."""
    env = E.DexGoEnv(24, [HEAVY, TRAIN1, HEX], seed=0, nthread=1, randomize=False, **CHECK_PHYSICS)
    for axial in (-0.03, -0.10, -0.14):
        r = G.run_check(env, HEAVY, _at(HEAVY, "pinch_across", axial))
        assert not r["accepted"].any(), axial
        assert np.array_equal(r["accepted"], _rule(r))
        assert np.all(r["max_rot"] >= r["settle_rot"]) and np.all(r["max_disp"] >= r["settle_disp"])
        if axial == -0.03:
            assert np.all(r["settle_rot"] > G.SETTLE_ROT_TOL) and r["rule_grasp"].any()
    r = G.run_check(env, TRAIN1, _at(TRAIN1, "pinch_across", -0.03, (120.0,)))
    assert r["settle_rot"][0] > max(G.SETTLE_ROT_TOL, np.deg2rad(30.0)) and not r["accepted"][0]
    r = G.run_check(env, HEX, _at(HEX, "pinch_across", 0.0, (60.0, 180.0, 240.0, 300.0)))  # ~5 mm, 2-4 deg
    assert r["accepted"].all(), (r["settle_disp"], np.degrees(r["settle_rot"]), np.degrees(r["shake_rot"]))


def test_envelop_seats_then_holds():
    """Ruling T4-i: an enveloping grasp of the light round rod 2 cm off centre seats onto the finger cage after the
    release, 12-15 deg and ~1 cm (beyond the 1 cm / 10 deg shake bound, within the 2 cm / 20 deg settle bound), then
    holds through the shake within ~2 deg / 1 mm of that stored pose: accepted."""
    env = E.DexGoEnv(3, [LIGHT], seed=0, nthread=1, randomize=False, **CHECK_PHYSICS)
    r = G.run_check(env, LIGHT, _at(LIGHT, "envelop_wrap", 0.02, (0.0, 90.0, 165.0)))
    assert np.all(r["settle_rot"] > G.ROT_TOL) and np.all(r["settle_rot"] <= np.deg2rad(16.0))
    assert np.all(r["settle_disp"] <= 0.015)
    assert np.all(r["shake_rot"] <= np.deg2rad(4.0)) and np.all(r["shake_disp"] <= 0.003)
    assert r["accepted"].all() and np.array_equal(r["accepted"], _rule(r))


def _grasp(oid, kind, axial, quat, q, cmd=None, roll=None, axial_meas=None):
    """A synthetic grasp; measured coordinates only when roll is given (else pair_stats uses the nominal ones)."""
    return G.Grasp(oid, kind, "pinch_across" if kind == "pinch" else "envelop_wrap", axial, 15.0,
                   np.r_[0.01, 0.02, 0.03, quat], np.full(20, q, np.float64), cmd,
                   None if roll is None else (axial if axial_meas is None else axial_meas), roll)  # fmt: skip


def _axis_quat(axis, deg):
    a = np.deg2rad(deg)
    return np.r_[np.cos(a / 2), np.sin(a / 2) * np.asarray(axis, np.float64) / np.linalg.norm(axis)]


def test_grasp_coords():
    """Measured coordinates: an untilted candidate measures its own axial (to the 1-2 mm its placement moves the axis
    point off the family's reference plane) and exactly its azimuth; the same pose rolled a further 20 deg about the
    object's long axis and slid 1.2 cm along it reports exactly that extra roll and shift."""
    for fam, pre in G.PRESHAPES.items():
        for axial, az in ((0.03, 30.0), (-0.05, 300.0), (0.0, 0.0)):
            R = G.object_rotation(pre, axial, az, np.zeros(3))
            pos = (G._envelop_pose if pre.type == "envelop" else G._pinch_pose)(pre, ROD20, axial, R)
            a0, r0 = G.grasp_coords(fam, np.r_[pos, nprot.mat_to_quat(R)])
            assert abs(a0 - axial) < 0.002, (fam, axial, a0)
            assert abs((r0 - az + 180.0) % 360.0 - 180.0) < 1e-9
            R2 = R @ G._rotz(-np.deg2rad(20.0))  # roll about the object's own axis: azimuth + 20 deg
            pos2 = pos - 0.012 * R[:, 2]  # the object 1.2 cm back along its axis: the grasp 1.2 cm further along it
            a1, r1 = G.grasp_coords(fam, np.r_[pos2, nprot.mat_to_quat(R2)])
            assert a1 == pytest.approx(a0 + 0.012, abs=1e-9)
            assert (r1 - r0 - 20.0 + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-9)
    # the seeded tilt about hand x is itself a roll: tilted candidates measure their azimuth +- 5 deg
    c = G.candidates(ROD20, "envelop_wrap")
    d = np.array([(G.grasp_coords(x.family, x.object_in_wrist)[1] - x.azimuth + 180.0) % 360.0 - 180.0 for x in c])
    assert np.abs(d).max() <= 5.0 + 1e-6 and np.abs(d).max() > 3.0


def test_library_roundtrip(tmp_path):
    """save_library writes split, object fingerprint, nominal and measured coordinates; load_library returns them,
    checks the files' identity against given objects (a train file read against test objects raises, as does a changed
    object or a file without identity) and computes measured coordinates for files that lack them; a second save is the
    whole library."""
    objs = [dataclasses.replace(ROD20, oid=3, split="train"), dataclasses.replace(LIGHT, oid=7, split="train")]
    rng = np.random.default_rng(0)
    grasps = []
    for oid in (3, 7):
        for i in range(5):
            q = rng.normal(size=4)
            fam = list(G.PRESHAPES)[i % len(G.PRESHAPES)]
            grasps.append(G.Grasp(oid, G.TYPES[i % 2], fam, float(rng.uniform(-0.1, 0.1)), float(15 * i),
                                  np.r_[rng.normal(size=3), q / np.linalg.norm(q)], rng.normal(size=20),
                                  None if i == 4 else rng.normal(size=20), float(rng.uniform(-0.1, 0.1)),
                                  float(rng.uniform(0, 360))))  # fmt: skip
    G.save_library(tmp_path / "train", grasps, objs)
    for lib in (G.load_library(tmp_path / "train"), G.load_library(tmp_path / "train", objs + [HEX])):
        assert sorted(lib) == [3, 7]
        for oid in (3, 7):
            want = [g for g in grasps if g.oid == oid]
            assert len(lib[oid]) == len(want)
            for a, b in zip(lib[oid], want):
                assert (a.oid, a.type, a.family, a.axial, a.azimuth) == (b.oid, b.type, b.family, b.axial, b.azimuth)
                assert (a.axial_meas, a.roll_meas) == (b.axial_meas, b.roll_meas)
                assert np.array_equal(a.object_in_wrist, b.object_in_wrist) and np.array_equal(a.finger_q, b.finger_q)
                assert (a.finger_cmd is None) == (b.finger_cmd is None)
                if b.finger_cmd is not None:
                    assert np.array_equal(a.finger_cmd, b.finger_cmd)
    z = np.load(tmp_path / "train" / "003.npz")
    assert str(z["split"]) == "train" and str(z["fingerprint"]) == G.object_fingerprint(objs[0])
    test_objs = [dataclasses.replace(o, split="test") for o in objs]
    with pytest.raises(ValueError, match="not among"):
        G.load_library(tmp_path / "train", test_objs)  # same oids, the other split
    with pytest.raises(ValueError, match="differs"):
        G.load_library(tmp_path / "train", [dataclasses.replace(objs[0], mass=0.21), objs[1]])
    with pytest.raises(ValueError, match="one split"):
        G.save_library(tmp_path / "mixed", grasps, objs + test_objs)
    # an older file without identity or measured coordinates: loads, measures, and fails an identity check
    old = tmp_path / "old"
    old.mkdir()
    g = G.candidates(ROD20, "envelop_wrap")[5]
    np.savez(old / "003.npz", type=np.array(["envelop"]), family=np.array(["envelop_wrap"]),
             axial=np.array([g.axial]), azimuth=np.array([g.azimuth]), object_in_wrist=g.object_in_wrist[None],
             finger_q=np.zeros((1, 20)))  # fmt: skip
    (h,) = G.load_library(old)[3]
    assert (h.axial_meas, h.roll_meas) == G.grasp_coords("envelop_wrap", g.object_in_wrist)
    with pytest.raises(ValueError, match="no split"):
        G.load_library(old, objs)
    # a second save is the whole library: object 3's file from the first one is gone
    G.save_library(tmp_path / "train", [g for g in grasps if g.oid == 7], objs)
    assert sorted(G.load_library(tmp_path / "train")) == [7]


def _lazy_load_library(path, objects=None):
    """The loader before ruling T4P2-c, verbatim apart from its name: it indexes the lazy NpzFile per grasp (re-reading
    every array for every grasp, ~13 s on the training library)."""
    by_key = {(o.split, o.oid): o for o in (objects or [])}
    out = {}
    for f in sorted(Path(path).glob("[0-9][0-9][0-9].npz")):
        z = np.load(f)
        oid = int(f.stem)
        if objects is not None:
            if "split" not in z or "fingerprint" not in z:
                raise ValueError(f"{f}: no split / object fingerprint to check against the given objects")
            key = (str(z["split"]), oid)
            if key not in by_key:
                raise ValueError(f"{f}: object {key} is not among the given objects")
            if str(z["fingerprint"]) != G.object_fingerprint(by_key[key]):
                raise ValueError(f"{f}: object {key} differs from the one the library was generated for")
        n = len(z["axial"])
        cmd = z["finger_cmd"] if "finger_cmd" in z else np.full((n, 20), np.nan)
        gs = []
        for i in range(n):
            fam, oiw = str(z["family"][i]), z["object_in_wrist"][i].copy()
            stored = "axial_meas" in z
            meas = (float(z["axial_meas"][i]), float(z["roll_meas"][i])) if stored else G.grasp_coords(fam, oiw)
            c = None if np.isnan(cmd[i]).all() else cmd[i].copy()
            gs.append(G.Grasp(oid, str(z["type"][i]), fam, float(z["axial"][i]), float(z["azimuth"][i]), oiw,
                              z["finger_q"][i].copy(), c, *meas))  # fmt: skip
        out[oid] = gs
    return out


def _same_library(a: dict, b: dict) -> None:
    assert list(a) == list(b)
    for oid in a:
        assert len(a[oid]) == len(b[oid])
        for x, y in zip(a[oid], b[oid]):
            for f in dataclasses.fields(G.Grasp):
                u, v = getattr(x, f.name), getattr(y, f.name)
                if isinstance(u, np.ndarray) or isinstance(v, np.ndarray):
                    assert u.dtype == v.dtype and np.array_equal(u, v), (oid, f.name)
                else:
                    assert type(u) is type(v) and u == v, (oid, f.name)


REAL_TRAIN = Path(__file__).resolve().parents[1] / "data" / "dexgo" / "grasps" / "train"


def test_load_library_matches_lazy_loader(tmp_path):
    """Ruling T4P2-c: load_library reads each file's arrays once and returns exactly what the per-grasp lazy loader
    did, with and without objects, on a saved library (a grasp without finger commands among them), a file without
    identity or measured coordinates, and real library files where they are present (read-only, copied)."""
    objs = [dataclasses.replace(ROD20, oid=3, split="train"), dataclasses.replace(LIGHT, oid=7, split="train")]
    rng = np.random.default_rng(1)
    grasps = []
    for oid in (3, 7):
        for i in range(6):
            q = rng.normal(size=4)
            fam = list(G.PRESHAPES)[i % len(G.PRESHAPES)]
            grasps.append(G.Grasp(oid, G.PRESHAPES[fam].type, fam, float(rng.uniform(-0.1, 0.1)), float(15 * i),
                                  np.r_[rng.normal(size=3), q / np.linalg.norm(q)], rng.normal(size=20),
                                  None if i == 4 else rng.normal(size=20), float(rng.uniform(-0.1, 0.1)),
                                  float(rng.uniform(0, 360))))  # fmt: skip
    G.save_library(tmp_path / "train", grasps, objs)
    _same_library(G.load_library(tmp_path / "train"), _lazy_load_library(tmp_path / "train"))
    _same_library(G.load_library(tmp_path / "train", objs), _lazy_load_library(tmp_path / "train", objs))
    old = tmp_path / "old"
    old.mkdir()
    g = G.candidates(ROD20, "envelop_wrap")[5]
    np.savez(old / "003.npz", type=np.array(["envelop"]), family=np.array(["envelop_wrap"]),
             axial=np.array([g.axial]), azimuth=np.array([g.azimuth]), object_in_wrist=g.object_in_wrist[None],
             finger_q=np.zeros((1, 20)))  # fmt: skip
    _same_library(G.load_library(old), _lazy_load_library(old))
    with pytest.raises(ValueError, match="no split"):
        G.load_library(old, objs)
    if REAL_TRAIN.exists():
        real = tmp_path / "real"
        real.mkdir()
        for oid in (13, 16, 36, 116):
            shutil.copy(REAL_TRAIN / f"{oid:03d}.npz", real)
        _same_library(G.load_library(real, train_objects()), _lazy_load_library(real, train_objects()))


def test_pair_stats():
    """Pairs are pinch / envelop grasps of an object at most 3 cm apart along the axis and, for the gate, on the same
    side of its centre (held the same way round; axial 0 counts as the +z side): rotation (deg) between their object
    poses in the wrist frame, finger change = mean |dq| over the 20 joints (deg), also per finger. "any_end" drops the
    same-side condition: a pinch at 0.0 and an envelop at -0.01 straddle the centre and pair only there."""
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    lib = {
        0: [_grasp(0, "pinch", 0.0, ident, 0.0),
            _grasp(0, "envelop", 0.02, _axis_quat([0, 0, 1], 90.0), 0.5),  # same end: 90 deg, 28.6 deg
            _grasp(0, "envelop", -0.01, -_axis_quat([1, 0, 0], 170.0), 0.2),  # straddles the centre: any end only
            _grasp(0, "envelop", 0.10, _axis_quat([0, 1, 0], 180.0), 1.0)],  # 10 cm away: no pair
        1: [_grasp(1, "pinch", 0.0, ident, 0.0)],  # no envelop grasp: no pairs
        2: [_grasp(2, "pinch", -0.05, ident, 0.3),
            _grasp(2, "envelop", -0.08, _axis_quat([1, 1, 0], 30.0), 0.3)],  # same (-z) end, 3 cm: 30 deg, 0 deg
    }  # fmt: skip
    s = G.pair_stats(lib)
    assert s["pairs"] == 2
    assert s["rotation_mean"] == pytest.approx(60.0) and s["rotation_max"] == pytest.approx(90.0)
    assert s["finger_mean"] == pytest.approx(np.degrees(0.25)) and s["finger_max"] == pytest.approx(np.degrees(0.5))
    assert s["finger_mean_per_finger"] == pytest.approx(dict.fromkeys(G.FINGERS, np.degrees(0.25)))
    assert s["rotation_nearest_mean"] == pytest.approx(60.0)
    assert s["rotation_by_roll_difference"]["0-15"] == {"pairs": 2, "rotation_mean": pytest.approx(60.0)}  # azimuth 15
    a = s["any_end"]
    assert a["pairs"] == 3
    assert a["rotation_mean"] == pytest.approx((90.0 + 170.0 + 30.0) / 3) and a["rotation_max"] == pytest.approx(170.0)
    assert a["finger_mean"] == pytest.approx(np.degrees(0.7) / 3) and a["finger_max"] == pytest.approx(np.degrees(0.5))
    assert a["rotation_nearest_mean"] == pytest.approx((90.0 + 30.0) / 2)
    assert np.array_equal(G.end_side([-0.01, 0.0, 0.01]), [-1, 1, 1])
    assert G.pair_stats({1: lib[1]}) == {"pairs": 0, "any_end": {"pairs": 0}}


def test_pair_stats_measured_coords():
    """With measured coordinates stored, pairs use them: a grasp whose nominal axial is 1 cm from its partner but whose
    measured axial moved 4 cm away no longer pairs; rotation is binned by the |difference| of the measured rolls; the
    finger change is per finger (only the thumb moved here)."""
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    p = _grasp(0, "pinch", 0.02, ident, 0.0, roll=10.0)
    q_v = np.zeros(20)
    q_v[:4] = 0.4
    near = G.Grasp(0, "envelop", "envelop_wrap", 0.03, 15.0, np.r_[0.0, 0.0, 0.0, _axis_quat([0, 0, 1], 100.0)], q_v,
                   None, 0.03, 100.0)  # fmt: skip
    far = G.Grasp(0, "envelop", "envelop_wrap", 0.03, 15.0, np.r_[0.0, 0.0, 0.0, _axis_quat([0, 0, 1], 20.0)], q_v,
                  None, 0.07, 20.0)  # nominally 1 cm away, measured 5 cm  # fmt: skip
    s = G.pair_stats({0: [p, near, far]})
    assert s["pairs"] == 1 and s["rotation_mean"] == pytest.approx(100.0)
    bins = s["rotation_by_roll_difference"]
    assert bins["45-90"]["pairs"] == 0 and bins["90-180"] == {"pairs": 1, "rotation_mean": pytest.approx(100.0)}
    assert s["finger_mean_per_finger"]["thumb"] == pytest.approx(np.degrees(0.4))
    assert s["finger_mean_per_finger"]["index"] == 0.0
