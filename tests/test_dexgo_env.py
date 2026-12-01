"""DexGO environment (supermimic_mlx.dex.dexgo.env): the incremental wrist action (tracking, rotation across pi), finger
command clipping, grasp resets (object placement, no penetration after an object swap), Table S1 randomization, force
pulses and seed determinism; Phase 2's wrist-frame action option, resets into the grasp's finger command and
instability detection."""

import mujoco
import numpy as np
import pytest

from supermimic_mlx.dex.dexgo import env as E
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo.objects import COM_RANGE, FRICTION_RANGE, MASS_RANGE, com
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects

TEST = _test_objects()
OBJ = TEST[:4]
CENTRE = np.array(sc.WORKSPACE_CENTRE)
FAR = np.array([0.4, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # 40 cm beside the wrist: falls clear of the hand


def _qmul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, np.float64), np.asarray(b, np.float64))
    return out


def _qconj(q):
    return np.asarray(q, np.float64) * np.array([1.0, -1.0, -1.0, -1.0])


def _rotvec(q):
    """World-frame rotation vector of unit quaternion q (the shorter way round)."""
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, np.asarray(q, np.float64) * np.sign(q[0] or 1.0), 1.0)
    return v


def _angle(a, b):
    """Angle (rad) between orientations a and b."""
    return 2.0 * np.arccos(min(1.0, abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))))


def _axis_quat(axis, angle):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, np.float64) / np.linalg.norm(axis), angle)
    return q


def _reset(env, ids, wrist_quat, finger_q=None, object_in_wrist=FAR, object_ids=None, wrist_pos=CENTRE):
    k = len(ids)
    env.reset(np.asarray(ids), np.zeros(k, np.int64) if object_ids is None else np.asarray(object_ids),
              np.broadcast_to(wrist_pos, (k, 3)), np.broadcast_to(wrist_quat, (k, 4)),
              np.zeros((k, 20)) if finger_q is None else np.broadcast_to(finger_q, (k, 20)),
              np.broadcast_to(object_in_wrist, (k, 7)))  # fmt: skip


def test_wrist_tracks_step():
    """A full action along one axis moves the (tilted, free) wrist 3 cm / 0.06 rad in the world frame within 10 % in one
    control step, with no overshoot over the next three zero-action steps."""
    env = E.DexGoEnv(6, OBJ[:1], seed=0, nthread=1, randomize=False)
    q0 = _axis_quat([1.0, 1.0, 0.0], np.deg2rad(40.0))
    _reset(env, np.arange(6), q0)
    s0 = env.state()
    a = np.zeros((6, 26))
    a[np.arange(6), np.arange(6)] = 1.0  # worlds 0-2: a_p = e_x, e_y, e_z; worlds 3-5: a_r = e_x, e_y, e_z
    reached = []
    for k in range(4):
        s = env.step(a if k == 0 else np.zeros((6, 26)))
        pos = [(s["wrist_pos"][w] - s0["wrist_pos"][w])[w] / 0.03 for w in range(3)]
        rot = [_rotvec(_qmul(s["wrist_quat"][w], _qconj(s0["wrist_quat"][w])))[w - 3] / 0.06 for w in range(3, 6)]
        reached.append(pos + rot)
    reached = np.array(reached)
    assert np.all((reached[0] >= 0.9) & (reached[0] <= 1.1)), reached[0]
    assert reached[1:].max() <= 1.0, reached
    # off-axis motion stays small: translation worlds keep their orientation, rotation worlds their position
    s = env.state()
    for w in range(3):
        d = s["wrist_pos"][w] - s0["wrist_pos"][w]
        assert np.abs(np.delete(d, w)).max() < 1e-3
        assert _angle(s["wrist_quat"][w], q0) < 0.01
    for w in range(3, 6):
        rv = _rotvec(_qmul(s["wrist_quat"][w], _qconj(s0["wrist_quat"][w])))
        assert np.abs(np.delete(rv, w - 3)).max() < 1e-3
        assert np.abs(s["wrist_pos"][w] - s0["wrist_pos"][w]).max() < 1e-3


def test_rotation_wrap():
    """Rotating steadily through 180 deg (about the axis the wrist is already turned 170 deg about, and about another):
    the target is always exactly 0.06 rad from the measured pose and never jumps more than 0.061 rad between steps."""
    env = E.DexGoEnv(2, OBJ[:1], seed=0, nthread=1, randomize=False)
    axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    q0 = _axis_quat(axis, np.deg2rad(170.0))
    _reset(env, np.arange(2), q0)
    a = np.zeros((2, 26))
    a[0, 3:6] = axis  # |a_r| = 1: 0.06 rad
    a[1, 3:6] = (1.0, 0.0, 0.0)
    prev_target, prev_meas = None, env.state()["wrist_quat"].copy()
    swept, w0 = np.zeros(2), []
    for _ in range(80):
        meas = env.state()["wrist_quat"].copy()
        s = env.step(a)
        target = env.mocap_quat[:, env.index.mocap_id].copy()
        for w in range(2):
            assert abs(_angle(target[w], meas[w]) - 0.06) < 1e-9
            if prev_target is not None:
                assert _angle(target[w], prev_target[w]) <= 0.061
            step = _angle(s["wrist_quat"][w], prev_meas[w])
            assert step <= 0.061
            swept[w] += step
        prev_target, prev_meas = target, s["wrist_quat"].copy()
        w0.append(s["wrist_quat"][0, 0])
    assert swept.min() > np.pi  # both went more than half a turn
    # world 0 crossed 180 deg about its axis (where its rotation vector wraps): its quaternion's w = cos(angle / 2),
    # continuous in MuJoCo's integration, changed sign; and its net rotation is about the commanded axis
    assert q0[0] > 0.0 and min(w0) < -0.5
    net = _rotvec(_qmul(env.state()["wrist_quat"][0], _qconj(q0)))
    assert abs(net @ axis) / np.linalg.norm(net) > 0.99


def test_finger_clip():
    env = E.DexGoEnv(1, OBJ[:1], seed=0, nthread=1, randomize=False)
    _reset(env, [0], (1.0, 0.0, 0.0, 0.0))
    lo, hi = env.model.jnt_range[env.model.actuator_trnid[env.index.finger_act, 0]].T
    for sign, limit in ((1.0, hi), (-1.0, lo)):
        a = np.zeros((1, 26))
        a[:, 6:] = sign
        for _ in range(int(np.ceil((hi - lo).max() / 0.0417)) + 10):  # 10 steps past the farthest limit
            s = env.step(a)
            assert np.all((s["finger_cmd"] >= lo) & (s["finger_cmd"] <= hi))
            assert np.array_equal(env.ctrl[:, env.index.finger_act], s["finger_cmd"])
        assert np.array_equal(s["finger_cmd"][0], limit)
        s = env.step(-a)  # one step back: exactly one increment, no wind-up
        assert np.allclose(s["finger_cmd"][0], limit - sign * 0.0417, rtol=0, atol=1e-12)
        a2 = np.zeros((1, 26))
        a2[:, 6:] = 3.0 * sign  # actions are clipped to [-1, 1]
        s = env.step(a2)
        assert np.allclose(s["finger_cmd"][0], limit, rtol=0, atol=1e-12)


def test_reset_places_object():
    rng = np.random.default_rng(3)
    env = E.DexGoEnv(4, OBJ, seed=0, nthread=1, randomize=True)
    env.step(rng.uniform(-1, 1, (4, 26)))  # some motion and pulses to clear
    ids, objs = np.array([2, 0, 3]), np.array([1, 3, 2])
    wp = CENTRE + rng.uniform(-0.2, 0.2, (3, 3))
    wq = rng.normal(size=(3, 4))
    fq = rng.uniform(-0.3, 0.8, (3, 20))
    ow = np.concatenate((rng.uniform(-0.1, 0.1, (3, 3)), rng.normal(size=(3, 4))), -1)
    before = env.state()
    env.reset(ids, objs, wp, wq, fq, ow)
    s = env.state()
    lo, hi = env.finger_lo, env.finger_hi
    for i, w in enumerate(ids):
        q = wq[i] / np.linalg.norm(wq[i])
        p_obj, q_obj = np.zeros(3), _qmul(q, ow[i, 3:] / np.linalg.norm(ow[i, 3:]))
        mujoco.mju_rotVecQuat(p_obj, ow[i, :3], q)
        assert np.abs(s["object_pos"][w] - (wp[i] + p_obj)).max() < 1e-6
        assert _angle(s["object_quat"][w], q_obj) < 1e-6
        assert np.abs(s["wrist_pos"][w] - wp[i]).max() < 1e-12 and _angle(s["wrist_quat"][w], q) < 1e-6
        assert np.allclose(env.mocap_pos[w, env.index.mocap_id], wp[i]) and _angle(env.mocap_quat[w, 0], q) < 1e-6
        assert np.allclose(s["finger_q"][w], fq[i]) and np.array_equal(s["finger_cmd"][w], np.clip(fq[i], lo, hi))
        for key in ("wrist_vel", "finger_qd", "object_vel", "pulse"):
            assert np.all(s[key][w] == 0.0), key
        assert env.object_ids[w] == objs[i]
        # the body pose MuJoCo computed at the reset (xpos is the body origin)
        d = env.batch.get_data(int(w))
        assert np.abs(d.qpos[env.index.object_qpos[:3]] - s["object_pos"][w]).max() < 1e-12
    assert np.array_equal(s["wrist_pos"][1], before["wrist_pos"][1])  # world 1 untouched


def test_reset_rejects_bad_object_ids():
    env = E.DexGoEnv(2, OBJ[:2], seed=0, nthread=1, randomize=True)
    _reset(env, [0, 1], (1.0, 0.0, 0.0, 0.0), object_ids=[1, 0])
    before, ctx = env.state(), env.context()
    for bad in (-1, len(OBJ[:2])):
        with pytest.raises(ValueError, match="object ids"):
            _reset(env, [0, 1], (0.0, 1.0, 0.0, 0.0), object_ids=[0, bad])
    after = env.state()  # rejected before anything was reset
    assert all(np.array_equal(before[k], after[k]) for k in before) and np.array_equal(env.context(), ctx)
    assert np.array_equal(env.object_ids, [1, 0])


def test_reset_clips_fingers():
    """A finger pose 0.1 rad past a joint limit starts at the limit, commanded there."""
    env = E.DexGoEnv(1, OBJ[:1], seed=0, nthread=1, randomize=False)
    lo, hi = env.finger_lo, env.finger_hi
    fq = np.where(np.arange(20) % 2 == 0, hi + 0.1, lo - 0.1)
    _reset(env, [0], (1.0, 0.0, 0.0, 0.0), fq)
    s = env.state()
    want = np.where(np.arange(20) % 2 == 0, hi, lo)
    assert np.array_equal(s["finger_q"][0], want) and np.array_equal(s["finger_cmd"][0], want)
    assert np.array_equal(env.ctrl[0, env.index.finger_act], want)


def _hand_geoms(m, ix):
    collides = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    return [g for g in np.flatnonzero(collides) if m.geom_bodyid[g] not in (0, ix.object_body)]


PRESHAPE = np.array([-0.6, 0.0, 0.0, 0.0] + [0.25, 0.0, 0.2, 0.1] * 4)  # thumb swung back, fingers gently curled
ACROSS = _axis_quat([0.0, 1.0, 0.0], np.pi / 2)  # object axis (local z) along the wrist's x: across the palm


def _palm_grasp(p, gap=5e-4):
    """A hand-made palm grasp of object p: PRESHAPE, the object across the palm in front of it (the +y side, towards
    which the fingers flex), its centre at the height of the palm's centre, moved along y until its nearest hand geom
    is `gap` away (bisection in a model compiled for p alone). Returns object_in_wrist (7,)."""
    m, ix = sc.build_model([p])
    d, hand = mujoco.MjData(m), _hand_geoms(m, ix)

    def dist(y):
        d.qpos[ix.wrist_qpos] = (*CENTRE, 1.0, 0.0, 0.0, 0.0)
        d.qpos[ix.finger_qpos] = PRESHAPE
        d.qpos[ix.object_qpos] = (*(CENTRE + (0.0, y, -0.045)), *ACROSS)
        mujoco.mj_forward(m, d)
        return min(mujoco.mj_geomDistance(m, d, ix.object_geom, int(g), 0.2, None) for g in hand)

    lo, hi = 0.0, 0.15
    assert dist(lo) < 0.0 < dist(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dist(mid) < gap else (lo, mid)
    return np.array([0.0, hi, -0.045, *ACROSS])


def _penetration(env, w):
    """Deepest hand-object penetration (m, >= 0) of world w, from the world's own model at its current state."""
    m, d = env.batch.get_model(w), env.batch.get_data(w)
    mujoco.mj_forward(m, d)
    dist = min(
        mujoco.mj_geomDistance(m, d, env.index.object_geom, int(g), 0.1, None) for g in _hand_geoms(m, env.index)
    )
    return max(0.0, -dist)


def test_reset_penetration():
    """Grasps of the thickest and thinnest test objects reset in turn into the same world: the new object's geometry
    is in force at once, so neither starts in penetration (< 2 mm); the reset state's contacts are current."""
    big, small = max(TEST, key=lambda p: p.width), min(TEST, key=lambda p: p.width)
    assert big.width - small.width > 0.015
    grasp = {0: _palm_grasp(big), 1: _palm_grasp(small)}
    env = E.DexGoEnv(2, [big, small], seed=0, nthread=1, randomize=True)
    palm = list(sc.SENSOR_BODIES).index("palm")
    for o in (0, 1, 0, 1):
        _reset(env, [0], (1.0, 0.0, 0.0, 0.0), PRESHAPE, grasp[o], object_ids=[o])
        assert _penetration(env, 0) < 2e-3, o
        assert not env.state()["contact"][0].any()  # 0.5 mm clear of the hand
        # 1 mm into the palm (still < 2 mm): the palm sensor reports the contact at the reset state
        _reset(env, [0], (1.0, 0.0, 0.0, 0.0), PRESHAPE, grasp[o] - [0, 1.5e-3, 0, 0, 0, 0, 0], object_ids=[o])
        s = env.state()
        assert 0.5e-3 < _penetration(env, 0) < 2e-3, o
        assert s["contact"][0, palm] and s["contact_force"][0, palm] > 0.0
    # a stale geometry would show: the big grasp's pose with the small object is far from the hand, and vice versa
    _reset(env, [0], (1.0, 0.0, 0.0, 0.0), PRESHAPE, grasp[1], object_ids=[0])
    assert _penetration(env, 0) > 0.5 * (big.width - small.width) - 2e-3


def test_randomization_ranges():
    n = 64
    env = E.DexGoEnv(n, OBJ, seed=5, nthread=2, randomize=True)
    objs = np.arange(n) % len(OBJ)
    _reset(env, np.arange(n), (1.0, 0.0, 0.0, 0.0), object_ids=objs)
    ctx = env.context()
    assert ctx.shape == (n, len(E.CONTEXT_FIELDS))
    mass, friction, offset, kp, kd = ctx.T
    frac = offset / np.array([OBJ[o].length for o in objs]) + 0.5
    for v, (lo, hi) in ((mass, MASS_RANGE), (friction, FRICTION_RANGE), (frac, COM_RANGE), (kp, (5.8, 6.2)),
                        (kd, (0.127, 0.156))):  # fmt: skip
        assert np.all((v >= lo) & (v <= hi)) and v.max() - v.min() > 0.5 * (hi - lo)
    # the model each world runs on carries them
    b, ix = env.batch, env.index
    ob, g, a = ix.object_body, ix.object_geom, ix.finger_act
    assert np.array_equal(b.expanded("body_mass")[:, ob], mass)
    assert np.allclose(b.expanded("body_ipos")[:, ob], np.stack([np.zeros(n), np.zeros(n), offset], -1), atol=1e-15)
    assert np.array_equal(b.expanded("geom_friction")[:, g, 0], friction)
    assert np.array_equal(b.expanded("actuator_gainprm")[:, a, 0], np.repeat(kp[:, None], 20, 1))
    assert np.array_equal(b.expanded("actuator_biasprm")[:, a, 1], np.repeat(-kp[:, None], 20, 1))
    assert np.array_equal(b.expanded("actuator_biasprm")[:, a, 2], np.repeat(-kd[:, None], 20, 1))
    for w in range(4):
        p = OBJ[objs[w]]
        f = ix.object_fields[(p.split, p.oid)]
        assert np.allclose(b.expanded("body_inertia")[w, ob], f.inertia * mass[w] / p.mass, rtol=1e-12)
        mw = b.get_model(w)
        assert mw.body_mass[ob] == mass[w] and mw.geom_rbound[g] == pytest.approx(f.geom_rbound, rel=1e-12)
    # a reset redraws; other worlds keep theirs
    _reset(env, np.arange(8), (1.0, 0.0, 0.0, 0.0), object_ids=objs[:8])
    ctx2 = env.context()
    assert np.all(ctx2[:8] != ctx[:8]) and np.array_equal(ctx2[8:], ctx[8:])
    # randomize=False: each object's own physics and the nominal gains, every reset
    fixed = E.DexGoEnv(8, OBJ, seed=5, nthread=1, randomize=False)
    for _ in range(2):
        _reset(fixed, np.arange(8), (1.0, 0.0, 0.0, 0.0), object_ids=np.arange(8) % 4)
        want = [[p.mass, p.friction, com(p)[2], 6.0, 0.14] for p in (OBJ[o] for o in np.arange(8) % 4)]
        assert np.array_equal(fixed.context(), np.array(want))
        mw = fixed.batch.get_model(3)
        assert mw.body_mass[ob] == OBJ[3].mass and np.allclose(mw.body_ipos[ob], com(OBJ[3]))
        assert np.allclose(mw.actuator_gainprm[a, 0], 6.0) and np.allclose(mw.actuator_biasprm[a, 1:3], (-6.0, -0.14))
        s = fixed.step(np.zeros((8, 26)))
        assert np.all(s["pulse"] == 0.0)


def test_nominal_gains_after_randomized():
    """Resetting without randomization after randomized resets restores the nominal gains in the physics too."""
    env = E.DexGoEnv(4, OBJ, seed=3, nthread=1, randomize=True)
    _reset(env, np.arange(4), (1.0, 0.0, 0.0, 0.0), object_ids=np.arange(4))
    a = env.index.finger_act
    assert not np.allclose(env.batch.expanded("actuator_gainprm")[:, a, 0], 6.0)
    env.randomize = False
    _reset(env, [1, 2], (1.0, 0.0, 0.0, 0.0), object_ids=[1, 2])
    gp, bp = env.batch.expanded("actuator_gainprm"), env.batch.expanded("actuator_biasprm")
    for w in (1, 2):
        assert np.all(gp[w, a, 0] == 6.0) and np.all(bp[w, a, 1] == -6.0) and np.all(bp[w, a, 2] == -0.14)
        assert np.array_equal(env.context()[w, 3:], [6.0, 0.14])
        mw = env.batch.get_model(w)
        assert np.all(mw.actuator_gainprm[a, 0] == 6.0) and np.all(mw.actuator_biasprm[a, 1:3] == (-6.0, -0.14))
    for w in (0, 3):  # not reset: still randomized
        assert gp[w, a[0], 0] == env.context()[w, 3] != 6.0


def test_force_pulse_stats():
    n, steps = 16, 2000
    env = E.DexGoEnv(n, OBJ, seed=11, nthread=2, randomize=True)
    _reset(env, np.arange(n), (1.0, 0.0, 0.0, 0.0), object_ids=np.arange(n) % len(OBJ))
    mass = env.context()[:, 0]
    pulses = np.zeros((steps, n, 3))
    for t in range(steps):
        pulses[t] = env.step(np.zeros((n, 26)))["pulse"]
    on = np.any(pulses != 0.0, -1)
    assert abs(on.mean() - 0.25) < 0.03
    per_kg = (pulses / mass[None, :, None])[on]  # (k, 3)
    assert np.all(np.abs(per_kg.std(0) / 2.0 - 1.0) < 0.1), per_kg.std(0)
    assert np.all(np.abs(per_kg.mean(0)) < 0.1)


def test_pulse_acts_for_one_step():
    """The reported pulse is the force on the object's centre of mass during that control step's physics (a falling
    object, clear of the hand: dv = (g + pulse / mass) x 0.05 s, and no spin)."""
    env = E.DexGoEnv(8, OBJ, seed=2, nthread=1, randomize=True)
    _reset(env, np.arange(8), (1.0, 0.0, 0.0, 0.0), object_ids=np.arange(8) % 4)
    mass = env.context()[:, 0]
    s0 = env.state()
    seen = 0
    for _ in range(6):
        s = env.step(np.zeros((8, 26)))
        dv = s["object_vel"][:, :3] - s0["object_vel"][:, :3]
        expect = (np.array([0.0, 0.0, -9.81]) + s["pulse"] / mass[:, None]) * 0.05
        assert np.abs(dv - expect).max() < 1e-6
        assert np.abs(s["object_vel"][:, 3:]).max() < 1e-9
        assert np.all(env.xfrc[:, env.index.object_body] == 0.0)  # cleared after the step: direct batch steps see none
        seen += int(np.any(s["pulse"] != 0.0, -1).sum())
        s0 = s
    assert seen > 0


def test_no_stale_pulse_after_randomize_off():
    """Turning randomize off stops pulses at the next step, on every world, reset or not: the pulse drawn while
    randomizing does not persist (the falling object accelerates at g alone)."""
    env = E.DexGoEnv(8, OBJ, seed=2, nthread=1, randomize=True)
    _reset(env, np.arange(8), (1.0, 0.0, 0.0, 0.0), object_ids=np.arange(8) % 4)
    for _ in range(20):
        s = env.step(np.zeros((8, 26)))
        if np.any(s["pulse"] != 0.0):
            break
    assert np.any(s["pulse"] != 0.0)
    env.randomize = False
    s0 = s
    s = env.step(np.zeros((8, 26)))
    assert np.all(s["pulse"] == 0.0)
    dv = s["object_vel"][:, :3] - s0["object_vel"][:, :3]
    assert np.abs(dv - np.array([0.0, 0.0, -9.81]) * 0.05).max() < 1e-6


def test_seed_determinism():
    def run(seed):
        env = E.DexGoEnv(8, OBJ, seed=seed, nthread=2, randomize=True)
        rng = np.random.default_rng(0)
        _reset(env, np.arange(8), (1.0, 0.0, 0.0, 0.0), PRESHAPE, (0.0, 0.05, -0.045, *ACROSS), np.arange(8) % 4)
        out = [env.context()]
        for t in range(8):
            out.append(env.step(rng.uniform(-1, 1, (8, 26))))
            if t == 4:
                _reset(env, [1, 6], (1.0, 0.0, 0.0, 0.0), object_ids=[3, 0])
                out.append(env.context())
        return out

    a, b, c = run(7), run(7), run(8)
    for x, y in zip(a, b):
        if isinstance(x, dict):
            assert all(np.array_equal(x[k], y[k]) for k in x)
        else:
            assert np.array_equal(x, y)
    assert not np.array_equal(a[0], c[0])
    assert set(a[1]) == set(E.state_fields())
    for k, (shape, dtype) in E.state_fields().items():
        assert a[1][k].shape == (8, *shape) and a[1][k].dtype == dtype, k


# ---------------------------------------------------------------- Phase 2: training options
def _wrist_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, np.float64))
    return m.reshape(3, 3)


def _deg_between(u, v):
    return np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0)))


def test_reset_finger_cmd():
    """Reset into the grasp's finger command: the joints at finger_q, the commands and the finger ctrl at the clipped
    command; a row containing NaN falls back to finger_q, and so does omitting the argument (Phase 1)."""
    n = 3
    env = E.DexGoEnv(n, OBJ[:1], seed=0, nthread=1, randomize=False)
    lo, hi = env.finger_lo, env.finger_hi
    fq = lo + np.array([[0.3], [0.5], [0.7]]) * (hi - lo)  # per world, so misplaced rows would show
    fq[:, ::3] = hi[::3] - 0.05  # + 0.1 overshoots these joints' upper limits: their command is clipped
    cmd = fq + 0.1
    cmd[1, 7] = np.nan  # world 1's row is unusable
    ids = np.array([2, 0, 1])  # rows in any world order
    env.reset(ids, np.zeros(n, np.int64), np.broadcast_to(CENTRE, (n, 3)), np.broadcast_to((1.0, 0, 0, 0), (n, 4)),
              fq[ids], np.broadcast_to(FAR, (n, 7)), cmd[ids])  # fmt: skip
    s, act = env.state(), env.index.finger_act
    for w, want in ((0, np.clip(cmd[0], lo, hi)), (1, fq[1]), (2, np.clip(cmd[2], lo, hi))):
        assert np.array_equal(s["finger_cmd"][w], want), w
        assert np.array_equal(env.ctrl[w, act], want), w
        assert np.array_equal(s["finger_q"][w], fq[w]), w  # the joints stay at finger_q
    assert np.array_equal(s["finger_cmd"][0, ::3], hi[::3]) and np.all(s["finger_cmd"][0] > fq[0])
    # the command is in force: it holds over a zero-action step and the fingers move towards it
    s1 = env.step(np.zeros((n, 26)))
    assert np.array_equal(s1["finger_cmd"], s["finger_cmd"])
    assert np.mean(s1["finger_q"][0] - fq[0]) > 0.0
    # omitted: the commands at finger_q, as in Phase 1
    _reset(env, ids, (1.0, 0.0, 0.0, 0.0), fq[ids])
    s = env.state()
    assert np.array_equal(s["finger_cmd"], fq) and np.array_equal(env.ctrl[:, act], fq)
    with pytest.raises(ValueError):
        env.reset(ids, np.zeros(n, np.int64), np.broadcast_to(CENTRE, (n, 3)), np.broadcast_to((1.0, 0, 0, 0), (n, 4)),
                  fq[ids], np.broadcast_to(FAR, (n, 7)), cmd[:2])  # fmt: skip


def test_action_frame_option():
    """The world frame is the default (the grasp tool's); an unknown frame is rejected."""
    assert E.DexGoEnv(1, OBJ[:1], seed=0, nthread=1).action_frame == "world"
    with pytest.raises(ValueError, match="action_frame"):
        E.DexGoEnv(1, OBJ[:1], seed=0, nthread=1, action_frame="body")


def test_wrist_frame_action():
    """action_frame="wrist", the wrist tilted 40 deg about (1, 1, 0): a_p = e_x moves it 3 cm (10 %) along its own x
    axis, a_r = e_z turns it 0.06 rad (10 %) about its own z axis (both within 3 deg; the world's axes are 28 and 40
    deg away from them)."""
    env = E.DexGoEnv(2, OBJ[:1], seed=0, nthread=1, randomize=False, action_frame="wrist")
    q0 = _axis_quat([1.0, 1.0, 0.0], np.deg2rad(40.0))
    _reset(env, np.arange(2), q0)
    s0 = env.state()
    a = np.zeros((2, 26))
    a[0, 0] = 1.0  # world 0: a_p = e_x
    a[1, 5] = 1.0  # world 1: a_r = e_z
    s = env.step(a)
    R0 = _wrist_mat(s0["wrist_quat"][0])
    d = s["wrist_pos"][0] - s0["wrist_pos"][0]
    assert 0.9 <= np.linalg.norm(d) / 0.03 <= 1.1, np.linalg.norm(d)
    assert _deg_between(d, R0[:, 0]) < 3.0
    body = _rotvec(_qmul(_qconj(s0["wrist_quat"][1]), s["wrist_quat"][1]))  # the rotation R0^T R1, in the wrist frame
    assert 0.9 <= np.linalg.norm(body) / 0.06 <= 1.1, np.linalg.norm(body)
    assert _deg_between(body, np.array([0.0, 0.0, 1.0])) < 3.0


def test_wrist_frame_target_composes_on_the_right():
    """After a step, the wrist-frame target is the measured pose moved in its own frame: mocap_quat = q (x)
    rotvec_quat(0.06 a_r) (1e-9, either sign) and mocap_pos = p + R 0.03 a_p; the world-frame target composes on the
    left: rotvec_quat(0.06 a_r) (x) q and p + 0.03 a_p."""
    n, rng = 8, np.random.default_rng(4)
    wp, wq = CENTRE + rng.uniform(-0.1, 0.1, (n, 3)), rng.normal(size=(n, 4))
    a0, a = rng.uniform(-1.0, 1.0, (n, 26)), rng.uniform(-1.0, 1.0, (n, 26))
    for frame in ("wrist", "world"):
        env = E.DexGoEnv(n, OBJ[:1], seed=0, nthread=1, randomize=False, action_frame=frame)
        env.reset(np.arange(n), np.zeros(n, np.int64), wp, wq, np.zeros((n, 20)), np.broadcast_to(FAR, (n, 7)))
        env.step(a0)  # a measured pose off the reset one
        s0 = env.state()
        env.step(a)
        mid = env.index.mocap_id
        for w in range(n):
            q, inc = s0["wrist_quat"][w], E.rotvec_quat(0.06 * a[w, 3:6])
            want = _qmul(q, inc) if frame == "wrist" else _qmul(inc, q)
            got = env.mocap_quat[w, mid]
            assert min(np.abs(got - want).max(), np.abs(got + want).max()) < 1e-9, (frame, w)
            dp = _wrist_mat(q) @ (0.03 * a[w, :3]) if frame == "wrist" else 0.03 * a[w, :3]
            assert np.abs(env.mocap_pos[w, mid] - (s0["wrist_pos"][w] + dp)).max() < 1e-12, (frame, w)


def test_unstable_flags_only_bad_worlds():
    """NaN in world 2's object velocity before a step (MuJoCo resets that world during the step: its state is finite
    again, its clock behind) and world 1's object 3.5 m away flag those worlds alone, steps later too; resetting
    them clears the flags."""
    n, zero = 4, np.zeros((4, 26))
    env = E.DexGoEnv(n, OBJ, seed=0, nthread=1, randomize=True)
    _reset(env, np.arange(n), (1.0, 0.0, 0.0, 0.0), object_ids=np.arange(n))
    for _ in range(3):
        env.step(zero)
    assert not env.unstable().any()
    env.qvel[2, env.index.object_dof[0]] = np.nan
    env.step(zero)
    assert np.isfinite(env.qpos).all() and np.isfinite(env.qvel).all()  # MuJoCo reset world 2: nothing non-finite
    assert env.time[2] < 4 * 0.05 - 1e-6 and np.allclose(env.time[[0, 1, 3]], 4 * 0.05, rtol=0, atol=1e-12)
    assert env.unstable().tolist() == [False, False, True, False]
    causes = env.unstable_causes()
    assert {k: v.tolist() for k, v in causes.items() if v.any()} == {"clock": [False, False, True, False],
                                                                     "warning": [False, False, True, False]}  # fmt: skip
    env.qpos[1, env.index.object_qpos[:3]] = CENTRE + (3.5, 0.0, 0.0)
    assert env.unstable().tolist() == [False, True, True, False]
    for _ in range(2):
        env.step(zero)
        assert env.unstable().tolist() == [False, True, True, False]
    _reset(env, [2, 1], (1.0, 0.0, 0.0, 0.0), object_ids=[2, 1])
    assert not env.unstable().any()
    for _ in range(3):
        env.step(zero)
        assert not env.unstable().any()


def test_unstable_thresholds():
    """Each criterion on its own, on a world at rest: an object velocity axis beyond 80 m/s, a finger beyond 80 rad/s,
    the wrist or object beyond 3 m of the workspace centre, a non-finite qpos, a clock behind the control steps since
    the reset (as MuJoCo's reset leaves it); just inside every threshold is stable."""
    n = 8
    env = E.DexGoEnv(n, OBJ[:1], seed=0, nthread=1, randomize=False)
    ix = env.index
    _reset(env, np.arange(n), (1.0, 0.0, 0.0, 0.0))
    env.step(np.zeros((n, 26)))
    assert not env.unstable().any()
    env.qvel[0, ix.object_dof[1]] = -81.0
    env.qvel[1, ix.finger_dof[13]] = 81.0
    env.qpos[2, ix.wrist_qpos[:3]] = CENTRE + (0.0, 0.0, 3.1)
    env.qpos[3, ix.object_qpos[:3]] = CENTRE + (-2.2, 2.2, 0.0)  # 3.11 m: the distance, not an axis
    env.qpos[4, ix.object_qpos[3]] = np.inf
    env.time[5] -= 0.05 / 6  # one physics step behind
    env.qvel[6, ix.object_dof[:3]] = 79.0  # world 6: just inside every threshold
    env.qvel[6, ix.finger_dof] = -79.0
    env.qvel[6, ix.object_dof[3:]] = 500.0  # the object's spin is not a criterion
    env.qpos[6, ix.object_qpos[:3]] = CENTRE + (0.0, 2.9, 0.0)
    env.qpos[6, ix.wrist_qpos[:3]] = CENTRE + (2.9, 0.0, 0.0)
    assert env.unstable().tolist() == [True] * 6 + [False, False]
    # unstable_causes(): each criterion apart (M1), unstable() their union
    causes = env.unstable_causes()
    assert tuple(causes) == E.UNSTABLE_CAUSES == ("nonfinite", "far", "fast", "clock", "warning")
    assert {k: np.flatnonzero(v).tolist() for k, v in causes.items()} == {"nonfinite": [4], "far": [2, 3],
                                                                          "fast": [0, 1], "clock": [5], "warning": []}  # fmt: skip


def test_unstable_direct_batch_steps():
    """Ruling R2-3: stepping env.batch directly (grasps.run_check does) puts the clock ahead of the env's control
    steps, which is not an instability; MuJoCo's reset after a bad value is still flagged when it happens in such a
    step, or in a world's first control step after a reset (its restarted clock then shows the expected 0.05 s)."""
    n, zero = 4, np.zeros((4, 26))
    env = E.DexGoEnv(n, OBJ, seed=0, nthread=1, randomize=False)
    _reset(env, np.arange(n), (1.0, 0.0, 0.0, 0.0), object_ids=np.arange(n))
    env.qvel[3, env.index.object_dof[2]] = np.nan
    env.step(zero)
    assert np.array_equal(env.time, np.full(n, env.time[0])) and np.isfinite(env.qvel[3]).all()
    assert env.unstable().tolist() == [False, False, False, True]
    for _ in range(5):
        env.batch.step(nstep=2)
        assert env.unstable().tolist() == [False, False, False, True]
    env.step(zero)
    assert env.unstable().tolist() == [False, False, False, True]
    env.qvel[0, env.index.object_dof[0]] = np.nan
    env.batch.step(nstep=2)
    assert env.unstable().tolist() == [True, False, False, True]
    _reset(env, [0, 3], (1.0, 0.0, 0.0, 0.0), object_ids=[0, 3])
    assert not env.unstable().any()


def test_unstable_clock_bit_exact():
    """The expected clock is summed as mj_step sums MuJoCo's, one timestep at a time, so the two agree bit for bit
    however long a world runs without a reset (a product steps x 0.05 s differs from the first step, and drifts past
    1e-9 s, which would flag the world, after 23,256 steps: 19 min); checked from a reset and from a large
    clock."""
    env = E.DexGoEnv(1, OBJ[:1], seed=0, nthread=1, randomize=False)
    _reset(env, [0], (1.0, 0.0, 0.0, 0.0), PRESHAPE, (0.0, 0.05, -0.045, *ACROSS))
    sc.hold_objects(env.batch, env.index, np.array([0]))
    for start in (None, 2048.01):  # 2048.01 s, ~41,000 steps in: there a product's rounding differs at once
        if start is not None:
            env.time[0] = env._clock[0] = start
        for _ in range(30):
            env.step(np.zeros((1, 26)))
            assert env.time[0] == env._clock[0] and not env.unstable()[0]
