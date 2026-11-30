"""DexGO grasp sampler (supermimic_mlx.dex.dexgo.grasps): the candidate grid and placement, the physics check (a centred
enveloping grasp held and the open hand not; an end-heavy object pinched towards its far end rejected because it slips
in the shake, a light rod pinched at its centre accepted), the library files and the pinch / envelop pair statistics."""

import dataclasses

import numpy as np
import pytest

from supermimic_mlx import nprot
from supermimic_mlx.dex.dexgo import env as E
from supermimic_mlx.dex.dexgo import grasps as G
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo.objects import ObjectParams

LIGHT = ObjectParams(0, "test", "round", 0.16, 0.035, 0.035, 1.0, 1.0, 0.15, 0.8, 0.5)
HEX = ObjectParams(1, "test", "hex", 0.14, 0.035, 0.035, 1.0, 1.0, 0.15, 0.8, 0.5)
HEAVY = ObjectParams(2, "test", "round", 0.30, 0.035, 0.035, 1.0, 1.0, 0.30, 0.8, 0.75)  # CoM 7.5 cm towards +z
ROD20 = ObjectParams(3, "test", "square", 0.20, 0.04, 0.04, 1.0, 1.0, 0.20, 0.7, 0.5)
PALM = list(sc.SENSOR_BODIES).index("palm")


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
    none within 1 cm, pinch_along 2-6 cm from an end; 24 azimuths each; tilts within 5 deg about hand x and z; the long
    axis along the family's hand axis; seeded; enveloping placements 2 mm clear of the palm (no palm contact at the
    reset, but contact once the object is moved 4 mm towards it)."""
    expect = {"pinch_across": np.arange(-9, 10), "pinch_along": np.r_[-8:-3, 4:9],
              "envelop_wrap": np.arange(-8, 9), "envelop_side": np.arange(-8, 9)}  # fmt: skip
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
    deg and the palm and >= 3 fingers touch it); the same candidates with the fingers left open are rejected."""
    cands = _at(LIGHT, "envelop_wrap", 0.0, (0.0, 90.0, 180.0, 270.0))
    env = E.DexGoEnv(4, [LIGHT], seed=0, nthread=1, randomize=False)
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


def test_end_heavy_pinch():
    """Review Focus 1: a 30 cm, 0.30 kg rod with its CoM at 0.75 of its length, pinched across 17.5 cm from its CoM
    (5 cm from the far end): every azimuth forms a pinch that holds through the settle (the stored grasp passes the
    contact rule), then turns by more than 10 deg in the shake and is rejected; 1 cm from the far end it does not even
    hold. The decision follows the max deviation over the window. A light hexagonal rod pinched at its centre is
    accepted (the check does not reject every pinch)."""
    env = E.DexGoEnv(24, [HEAVY, HEX], seed=0, nthread=1, randomize=False)
    far = _at(HEAVY, "pinch_across", -0.10)
    assert len(far) == 24
    r = G.run_check(env, HEAVY, far)
    assert r["rule_grasp"].all()
    assert not r["accepted"].any()
    assert np.all(r["max_rot"] > G.ROT_TOL)
    r = G.run_check(env, HEAVY, _at(HEAVY, "pinch_across", -0.14))
    assert not r["accepted"].any()
    rule = (r["max_disp"] <= G.POS_TOL) & (r["max_rot"] <= G.ROT_TOL) & r["rule_grasp"] & r["rule_end"]
    assert np.array_equal(r["accepted"], rule)
    r = G.run_check(env, HEX, _at(HEX, "pinch_across", 0.0, (0.0, 60.0, 120.0)))
    assert r["accepted"].all(), (r["max_disp"], np.degrees(r["max_rot"]))


def _grasp(oid, kind, axial, quat, q, cmd=None):
    return G.Grasp(oid, kind, "pinch_across" if kind == "pinch" else "envelop_wrap", axial, 15.0,
                   np.r_[0.01, 0.02, 0.03, quat], np.full(20, q, np.float64), cmd)  # fmt: skip


def _axis_quat(axis, deg):
    a = np.deg2rad(deg)
    return np.r_[np.cos(a / 2), np.sin(a / 2) * np.asarray(axis, np.float64) / np.linalg.norm(axis)]


def test_library_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    grasps = []
    for oid in (3, 7):
        for i in range(5):
            q = rng.normal(size=4)
            grasps.append(G.Grasp(oid, G.TYPES[i % 2], list(G.PRESHAPES)[i % 4], float(rng.uniform(-0.1, 0.1)),
                                  float(15 * i), np.r_[rng.normal(size=3), q / np.linalg.norm(q)], rng.normal(size=20),
                                  None if i == 4 else rng.normal(size=20)))  # fmt: skip
    G.save_library(tmp_path / "train", grasps)
    lib = G.load_library(tmp_path / "train")
    assert sorted(lib) == [3, 7]
    for oid in (3, 7):
        want = [g for g in grasps if g.oid == oid]
        assert len(lib[oid]) == len(want)
        for a, b in zip(lib[oid], want):
            assert (a.oid, a.type, a.family, a.axial, a.azimuth) == (b.oid, b.type, b.family, b.axial, b.azimuth)
            assert np.array_equal(a.object_in_wrist, b.object_in_wrist) and np.array_equal(a.finger_q, b.finger_q)
            assert (a.finger_cmd is None) == (b.finger_cmd is None)
            if b.finger_cmd is not None:
                assert np.array_equal(a.finger_cmd, b.finger_cmd)


def test_pair_stats():
    """Pairs are pinch / envelop grasps of an object at most 3 cm apart along the axis: rotation (deg) between their
    object poses in the wrist frame, finger change = mean |dq| over the 20 joints (deg)."""
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    lib = {
        0: [_grasp(0, "pinch", 0.0, ident, 0.0),
            _grasp(0, "envelop", 0.02, _axis_quat([0, 0, 1], 90.0), 0.5),  # pair: 90 deg, 28.6 deg
            _grasp(0, "envelop", -0.03, -_axis_quat([1, 0, 0], 30.0), 0.2),  # pair (3 cm, q and -q alike): 30, 11.5
            _grasp(0, "envelop", 0.10, _axis_quat([0, 1, 0], 180.0), 1.0)],  # 10 cm away: no pair
        1: [_grasp(1, "pinch", 0.0, ident, 0.0)],  # no envelop grasp: no pairs
        2: [_grasp(2, "pinch", 0.05, ident, 0.3), _grasp(2, "envelop", 0.05, _axis_quat([1, 1, 0], 120.0), 0.3)],
    }  # fmt: skip
    s = G.pair_stats(lib)
    rot, fin = np.array([90.0, 30.0, 120.0]), np.degrees([0.5, 0.2, 0.0])
    assert s["pairs"] == 3
    assert s["rotation_mean"] == pytest.approx(rot.mean()) and s["rotation_max"] == pytest.approx(120.0)
    assert s["finger_mean"] == pytest.approx(fin.mean()) and s["finger_max"] == pytest.approx(fin.max())
    assert s["rotation_nearest_mean"] == pytest.approx((30.0 + 120.0) / 2)
    assert G.pair_stats({1: lib[1]}) == {"pairs": 0}
