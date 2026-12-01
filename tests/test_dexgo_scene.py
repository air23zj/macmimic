"""DexGO scene (supermimic_mlx.dex.dexgo.scene): model layout, per-world object swap against dedicated models, swap
after a reset, per-world mass properties and mesh centring, the wrist weld, the object hold, and the contacts (the
elliptic cone): library grasps held still without creeping in the hand, and through a gentle wrist motion without
dropping."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from mujoco.batch import Batch

from supermimic_mlx import nprot
from supermimic_mlx.dex.dexgo import env as E
from supermimic_mlx.dex.dexgo import grasps
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo.goals import random_rotation
from supermimic_mlx.dex.dexgo.objects import com, mesh_vertices, primitive
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects
from supermimic_mlx.dex.dexgo.objects import train_objects as _train_objects

TRAIN, TEST = _train_objects(), _test_objects()
PRIM = next(p for p in TRAIN if primitive(p) is not None and p.section == "round")
BOX = next(p for p in TRAIN if primitive(p) is not None and p.section == "square")
TAPER = next(p for p in TRAIN if p.taper != 1.0 and p.section == "hex")
BULGE = next(p for p in TEST if p.bulge != 1.0 and p.section == "round")
TRAIN_TWIN = TRAIN[BULGE.oid]  # a train mesh with BULGE's oid: meshes are keyed by (split, oid)
OBJECTS = [PRIM, TAPER, BULGE, BOX, TRAIN_TWIN]
START = np.array([0.05, -0.03, 0.25, *(np.array([0.9, 0.3, -0.2, 0.1]) / np.linalg.norm([0.9, 0.3, -0.2, 0.1]))])


def _field(b, name):
    """A model field's per-world values (the shared model's where no world differs)."""
    v = b.expanded(name)
    return np.broadcast_to(getattr(b.model, name), (b.nsim, *getattr(b.model, name).shape)) if v is None else v


def _quat_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, np.float64))
    return R.reshape(3, 3)


def test_model_layout():
    m, ix = sc.build_model(OBJECTS)
    assert m.opt.timestep == 1.0 / 120.0 and sc.DECIMATION == 6
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST and m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    # the contacts (ruling P3-e): the elliptic cone at impratio 10, no noslip; both stay selectable (the grasp check's)
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and sc.CONE == "elliptic"
    assert m.opt.impratio == 10.0 and m.opt.noslip_iterations == sc.NOSLIP_ITERATIONS == 0
    mp, _ = sc.build_model([PRIM], noslip_iterations=5, cone="pyramidal")
    assert mp.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL and mp.opt.noslip_iterations == 5 and mp.opt.impratio == 10.0
    assert np.allclose(m.opt.gravity, (0.0, 0.0, -9.81))
    assert not m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_GRAVITY
    # 26 actuated DoF: the 6 wrist dofs (mocap weld) + 20 position-actuated fingers; then the object's 6
    assert len(ix.wrist_dof) + len(ix.finger_dof) == 26 and m.nu == 20 and m.nv == 32 and m.nq == 34
    assert np.array_equal(np.concatenate([ix.wrist_qpos, ix.finger_qpos, ix.object_qpos]), np.arange(34))
    assert np.array_equal(np.concatenate([ix.wrist_dof, ix.finger_dof, ix.object_dof]), np.arange(32))
    for name, body in (("wrist", ix.wrist_body), ("object", ix.object_body)):
        j = m.joint(name)
        assert j.type[0] == mujoco.mjtJoint.mjJNT_FREE and j.bodyid[0] == body
    assert np.array_equal(m.jnt_dofadr[m.actuator_trnid[ix.finger_act, 0]], ix.finger_dof)
    assert [m.joint(int(j)).name for j in m.actuator_trnid[ix.finger_act, 0]] == list(sc.FINGER_JOINTS)
    assert np.allclose(m.actuator_gainprm[ix.finger_act, 0], 6.0)
    assert np.allclose(m.actuator_biasprm[ix.finger_act, 1:3], (-6.0, -0.14))
    assert np.allclose(m.actuator_forcerange[ix.finger_act], (-2.0, 2.0))
    assert np.allclose(m.jnt_actfrcrange[m.actuator_trnid[ix.finger_act, 0]], (-2.0, 2.0))
    assert np.array_equal(m.actuator_ctrlrange[ix.finger_act], m.jnt_range[m.actuator_trnid[ix.finger_act, 0]])
    # the wrist: welded to the mocap target; massless, inertial frame at its origin (sane constraint scaling)
    w = m.equality("wrist_weld")
    assert w.type[0] == mujoco.mjtEq.mjEQ_WELD and m.eq_active0[w.id]
    assert (w.obj1id[0], w.obj2id[0]) == (ix.wrist_body, m.body("wrist_target").id)
    assert m.body_mocapid[m.body("wrist_target").id] == ix.mocap_id == 0
    assert m.body_mass[ix.wrist_body] == 0.0 and np.all(m.body_ipos[ix.wrist_body] == 0.0)
    assert m.body_invweight0[ix.wrist_body, 0] < 10.0
    # one object body with one collision geom, colliding with the hand and the floor
    assert m.body_geomnum[ix.object_body] == 1 and m.geom_bodyid[ix.object_geom] == ix.object_body
    g = ix.object_geom
    collides = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    hand = [i for i in np.flatnonzero(collides) if m.geom_bodyid[i] not in (0, ix.object_body)]
    assert len(hand) == 21  # palm + 4 per finger (links 2-4, tip)
    for other in [m.geom("floor").id, *hand]:
        assert (m.geom_contype[g] & m.geom_conaffinity[other]) or (m.geom_contype[other] & m.geom_conaffinity[g])
    assert m.geom_priority[g] > m.geom_priority[hand].max()
    hold = m.equality("object_hold")
    assert ix.object_hold_eq == hold.id and not m.eq_active0[hold.id] and hold.obj2id[0] == ix.object_body
    # 26 contact sensors with the object: found + net force each
    assert m.nsensor == 26 and np.all(m.sensor_type == mujoco.mjtSensor.mjSENS_CONTACT)
    keys = [f"tip{f}" for f in range(1, 6)] + [f"link{f}_{j}" for f in range(1, 6) for j in range(1, 5)] + ["palm"]
    assert list(ix.contact_sensor_adr) == keys
    assert [(s.start, s.stop) for s in ix.contact_sensor_adr.values()] == [(4 * i, 4 * i + 4) for i in range(26)]
    assert np.all(m.sensor_refid == ix.object_body) and np.all(m.sensor_dim == 4)
    assert set(ix.mesh_ids) == {(p.split, p.oid) for p in OBJECTS if mesh_vertices(p) is not None}
    assert mesh_vertices(TRAIN_TWIN) is not None and len({(p.split, p.oid) for p in OBJECTS}) == len(OBJECTS)
    assert ix.mesh_ids[(BULGE.split, BULGE.oid)] != ix.mesh_ids[(TRAIN_TWIN.split, TRAIN_TWIN.oid)]


def _fall(m, ix, nworld, assign, worlds):
    b = Batch(m, nworld, nthread=1)
    sc.assign_objects(b, m, ix, np.asarray(worlds), assign)
    qpos, ncon = b.bind("qpos"), b.bind("ncon")
    qpos[:, ix.object_qpos] = START
    b.step(nstep=64)
    return b, qpos.copy(), ncon.copy()


def _dedicated_fall(p):
    md, ixd = sc.build_model([p])
    d = mujoco.MjData(md)
    d.qpos[ixd.object_qpos] = START
    for _ in range(64):
        mujoco.mj_step(md, d)
    return d.qpos[ixd.object_qpos].copy(), d.ncon


def test_assign_parity():
    objects = [PRIM, TAPER, BULGE]  # one primitive, two meshes
    m, ix = sc.build_model(objects)
    assign = [TAPER, BULGE, PRIM, TAPER]  # world 2: back to the compiled object
    _, qpos, ncon = _fall(m, ix, 4, assign, [0, 1, 2, 3])
    for w, p in enumerate(assign):
        ref_q, ref_ncon = _dedicated_fall(p)
        assert ref_ncon > 0 and ref_q[2] < 0.1  # it reached the floor
        assert np.abs(qpos[w, ix.object_qpos[:3]] - ref_q[:3]).max() < 1e-6, p
        assert np.abs(qpos[w, ix.object_qpos[3:]] - ref_q[3:]).max() < 1e-6, p
        assert ncon[w] == ref_ncon, p


def test_swap_after_reset():
    plain = [p for p in TRAIN + TEST if p.taper == 1.0 and p.bulge == 1.0]
    small = min((p for p in plain if primitive(p) is not None), key=lambda p: p.thickness)
    big = max((p for p in plain if primitive(p) is None), key=lambda p: p.thickness)  # a plain hex mesh
    assert big.thickness - small.thickness > 0.015
    m, ix = sc.build_model([small, big])
    b = Batch(m, 2, nthread=1)
    sc.assign_objects(b, m, ix, np.array([0, 1]), [small, small])
    qpos = b.bind("qpos")
    b.step(nstep=60)
    sc.assign_objects(b, m, ix, np.array([0]), [big])
    b.reset(np.array([0]))
    assert np.allclose(qpos[0, ix.object_qpos], (*sc.OBJECT_POS0, *sc.OBJECT_QUAT0))
    b.step(nstep=150)
    assert abs(qpos[0, ix.object_qpos[2]] - big.thickness / 2) < 1e-3
    assert abs(qpos[1, ix.object_qpos[2]] - small.thickness / 2) < 1e-3
    # no stale bounding volume: world 0's bounds are those a model compiled with the big object has
    md, ixd = sc.build_model([big])
    gd, bd = ixd.object_geom, md.body_bvhadr[ixd.object_body]
    for name in ("geom_type", "geom_size", "geom_aabb", "geom_rbound", "geom_pos", "geom_quat", "geom_sameframe"):
        assert np.allclose(_field(b, name)[0, ix.object_geom], getattr(md, name)[gd], rtol=0, atol=1e-12), name
    assert np.allclose(_field(b, "bvh_aabb")[0, m.body_bvhadr[ix.object_body]], md.bvh_aabb[bd], rtol=0, atol=1e-12)


def test_per_world_mass_and_com():
    m, ix = sc.build_model(OBJECTS)
    assign = [BULGE, BOX, TAPER, PRIM, TRAIN_TWIN]
    b = Batch(m, 6, nthread=1)  # world 5 keeps the compiled object (PRIM)
    xipos, xpos = b.bind("xipos"), b.bind("xpos")
    sc.assign_objects(b, m, ix, np.arange(5), assign)
    b.forward()
    ob, g = ix.object_body, ix.object_geom
    mass, inertia, ipos = b.expanded("body_mass"), b.expanded("body_inertia"), b.expanded("body_ipos")
    for w, p in enumerate([*assign, PRIM]):
        md, ixd = sc.build_model([p])
        assert mass[w, ob] == p.mass and np.array_equal(ipos[w, ob], com(p))
        assert np.allclose(inertia[w, ob], md.body_inertia[ixd.object_body], rtol=1e-12)
        assert np.allclose(md.body_iquat[ixd.object_body], (1, 0, 0, 0))
        assert b.expanded("geom_friction")[w, g, 0] == p.friction
        # the dynamics use the CoM: xipos = xpos + R com
        R = _quat_mat(b.bind("qpos")[w, ix.object_qpos[3:]])
        assert np.allclose(xipos[w, ob], xpos[w, ob] + R @ com(p), atol=1e-12)
        verts = mesh_vertices(p)
        if verts is None:
            assert b.expanded("geom_dataid")[w, g] == -1 and np.allclose(b.expanded("geom_pos")[w, g], 0.0)
            continue
        # the mesh, as compiled (recentred on its own inertial frame), placed by the geom pose: the object's vertices
        mid = b.expanded("geom_dataid")[w, g]
        assert mid == ix.mesh_ids[(p.split, p.oid)]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
        placed = v @ _quat_mat(b.expanded("geom_quat")[w, g]).T + b.expanded("geom_pos")[w, g]
        assert np.abs(placed - verts).max() < 1e-6
    # a uniform-density primitive has the textbook inertia, scaled to the object's mass
    r, hl = primitive(PRIM)[1]
    assert np.allclose(inertia[3, ob], PRIM.mass * np.array([(3 * r**2 + 4 * hl**2) / 12] * 2 + [r**2 / 2]))


BOUND_FIELDS = ("geom_type", "geom_size", "geom_aabb", "geom_pos", "geom_quat", "geom_rbound")


def _bounds(fields, m, ix):
    """The object geom's fields named in BOUND_FIELDS, then its body's bounding volume, from (nworld, ...) fields."""
    return [fields(n)[:, ix.object_geom] for n in BOUND_FIELDS] + [fields("bvh_aabb")[:, m.body_bvhadr[ix.object_body]]]


def test_per_world_bounds():
    """Every world's geom and bounding volumes equal a model compiled with its object; a plain Batch.set_const (as a
    later randomization might call) leaves mesh objects a conservative radius, which set_const makes exact again."""
    m, ix = sc.build_model(OBJECTS)
    assign = [BULGE, BOX, TAPER, PRIM, TRAIN_TWIN]
    b = Batch(m, 6, nthread=1)  # world 5 keeps the compiled object with the conservative radius
    sc.assign_objects(b, m, ix, np.arange(5), assign)
    ref = []
    for p in assign:
        md, ixd = sc.build_model([p])
        ref.append([f[0] for f in _bounds(lambda n, md=md: getattr(md, n)[None], md, ixd)])
    largest = max(ix.object_fields[(p.split, p.oid)].geom_rbound for p in OBJECTS)
    assert _field(b, "geom_rbound")[5, ix.object_geom] == largest

    def check(exact):
        got = _bounds(lambda n: _field(b, n), m, ix)
        for w, p in enumerate(assign):
            for name, a, r in zip((*BOUND_FIELDS, "bvh_aabb"), got, ref[w]):
                if name == "geom_rbound" and not exact and primitive(p) is None:
                    assert a[w] == largest, p
                else:
                    assert np.allclose(a[w], r, rtol=0, atol=1e-12), (name, p)

    check(exact=True)
    b.set_const()
    check(exact=False)
    sc.set_const(b, ix, np.arange(5))
    check(exact=True)


def test_object_hold():
    m, ix = sc.build_model([TAPER])
    b = Batch(m, 2, nthread=1)
    qpos = b.bind("qpos")
    held = START + np.array([0.0, 0.0, 0.2, 0, 0, 0, 0])
    qpos[:, ix.object_qpos] = held
    sc.hold_objects(b, ix, np.array([0]))
    b.step(nstep=60)
    assert np.abs(qpos[0, ix.object_qpos] - held).max() < 1e-3  # held in place
    assert qpos[1, ix.object_qpos[2]] < 0.1  # the other world's object fell to the floor
    sc.set_const(b, ix)  # the per-world hold pose survives mj_setConst
    b.step(nstep=30)
    assert np.abs(qpos[0, ix.object_qpos] - held).max() < 1e-3
    sc.hold_objects(b, ix, np.array([0]), active=False)
    b.step(nstep=60)
    assert qpos[0, ix.object_qpos[2]] < 0.1


def test_wrist_weld_tracks_step():
    """A 3 cm / 0.06 rad wrist target step (target re-anchored on the measured pose each 6-step control step) is
    tracked to within 10 % in one control step, without overshoot over the next three."""
    m, ix = sc.build_model([PRIM])
    for kind in ("pos", "rot"):
        for axis in np.eye(3):
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            p0, q0 = d.qpos[ix.wrist_qpos[:3]].copy(), d.qpos[ix.wrist_qpos[3:]].copy()
            reached = []
            for k in range(4):
                p, q = d.qpos[ix.wrist_qpos[:3]].copy(), d.qpos[ix.wrist_qpos[3:]].copy()
                d.mocap_pos[0], d.mocap_quat[0] = p, q / np.linalg.norm(q)
                if k == 0 and kind == "pos":
                    d.mocap_pos[0] = p + 0.03 * axis
                elif k == 0:
                    dq = np.zeros(4)
                    mujoco.mju_axisAngle2Quat(dq, axis, 0.06)
                    mujoco.mju_mulQuat(d.mocap_quat[0], dq, q / np.linalg.norm(q))
                for _ in range(sc.DECIMATION):
                    mujoco.mj_step(m, d)
                    if kind == "pos":
                        reached.append(axis @ (d.qpos[ix.wrist_qpos[:3]] - p0) / 0.03)
                    else:
                        qi, rel, v = np.zeros(4), np.zeros(4), np.zeros(3)
                        mujoco.mju_negQuat(qi, q0)
                        mujoco.mju_mulQuat(rel, d.qpos[ix.wrist_qpos[3:]], qi)
                        mujoco.mju_quat2Vel(v, rel, 1.0)
                        reached.append(axis @ v / 0.06)
            assert 0.9 <= reached[sc.DECIMATION - 1] <= 1.1, (kind, axis)
            assert max(reached[sc.DECIMATION :]) <= 1.0, (kind, axis)


TEST_LIBRARY = Path(__file__).resolve().parents[1] / "data" / "dexgo" / "grasps" / "test"
NO_LIBRARY = "the DexGO grasp library (data/dexgo/grasps) is not generated"
HOLD_OBJECTS, HOLD_STEPS, SETTLE_STEPS = 8, 40, 10  # 8 grasps, held 2 s; the creep counts after the first 0.5 s
MOVE_OBJECTS, MOVE_STEPS, MOVE_AMPLITUDE = 16, 40, 0.3  # 16 grasps, 2 s of the gentle wrist motion
DROP_CM = 5.0  # dropped: the object more than 5 cm from its grasp (the wrist frame)


def _library_grasps(k: int, seed: int = 0):
    """k test-split objects, evenly spaced, one seeded library grasp each, the palm in a uniform random orientation as
    an episode draws it, reset into a DexGoEnv (the scene's contacts, no randomization: the objects' own physics; wrist
    frame actions, as training's). Returns the env and the grasps' object poses in the wrist frame (k, 7)."""
    objects = _test_objects()
    library = grasps.load_library(TEST_LIBRARY, objects)
    objects = [o for o in objects if library.get(o.oid)]
    sel = [objects[i] for i in np.linspace(0, len(objects) - 1, k).round().astype(int)]
    rng = np.random.default_rng(seed)
    held, wrist_quat = [], []
    for p in sel:
        held.append(library[p.oid][int(rng.integers(len(library[p.oid])))])
        wrist_quat.append(random_rotation(rng))
    env = E.DexGoEnv(k, sel, seed=0, nthread=1, randomize=False, action_frame="wrist")
    oiw = np.stack([g.object_in_wrist for g in held])
    cmd = np.stack([np.full(E.NF, np.nan) if g.finger_cmd is None else g.finger_cmd for g in held])
    env.reset(np.arange(k), np.arange(k), np.broadcast_to(sc.WORKSPACE_CENTRE, (k, 3)), np.stack(wrist_quat),
              np.stack([g.finger_q for g in held]), oiw, cmd)  # fmt: skip
    return env, oiw


def _in_hand(s) -> tuple[np.ndarray, np.ndarray]:
    """The object's position and rotation matrix in the wrist frame, from a step's state."""
    Rw = nprot.quat_to_mat(s["wrist_quat"])
    pos = np.einsum("nji,nj->ni", Rw, s["object_pos"] - s["wrist_pos"])
    return pos, np.swapaxes(Rw, -1, -2) @ nprot.quat_to_mat(s["object_quat"])


def _distance(pa, Ra, pb, Rb) -> tuple[np.ndarray, np.ndarray]:
    """Position (cm) and rotation (deg) distances between poses."""
    cos = (np.einsum("nij,nij->n", Ra, Rb) - 1.0) / 2.0
    return 100.0 * np.linalg.norm(pa - pb, axis=-1), np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


@pytest.mark.skipif(not TEST_LIBRARY.exists(), reason=NO_LIBRARY)
def test_library_grasps_hold_still():
    """Contact creep (rulings P3-c, P3-e): physics-checked library grasps held still (zero action: the wrist target
    re-anchored on the measured pose, the finger commands kept) for 2 s with the scene's elliptic cone (impratio 10, no
    noslip): no object drops, the object's wrist-frame pose ends within a mean 0.6 cm / 5 deg of the grasp's, and it
    moves a mean below 0.15 cm / 2 deg after the first 0.5 s (the creep). Measured: 0.46 cm / 3.7 deg in all (worst
    grasp 0.70 cm / 8.3 deg), mostly a settle in the first control step (0.26 cm / 2.5 deg: the library's grasps were
    settled under the pyramidal cone); after 0.5 s, 0.097 cm / 1.2 deg (worst 0.20 cm / 2.2 deg). With the pyramidal
    cone (impratio 10, ruling T4-a) the same grasps creep steadily: 0.31 cm / 3.7 deg in all, 0.20 cm / 2.7 deg after
    0.5 s (beyond the creep bound). Seed 0's draw, as the noslip test's: of ten seeded handfuls, the creep bound passes 6
    with the elliptic cone and none with the pyramidal; one object turning in the hand (up to 95 deg) is enough to break
    a mean of 8 (docs/dexgo_hillclimb.md, "Elliptic cone (ruling P3-e)")."""
    env, oiw = _library_grasps(HOLD_OBJECTS)
    assert env.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and env.model.opt.noslip_iterations == 0
    zero = np.zeros((HOLD_OBJECTS, E.NUM_ACTIONS))
    for t in range(1, HOLD_STEPS + 1):
        s = env.step(zero)
        if t == SETTLE_STEPS:
            settled = _in_hand(s)
    assert not env.unstable().any()
    p, R = _in_hand(s)
    drift_cm, drift_deg = _distance(p, R, oiw[:, :3], nprot.quat_to_mat(oiw[:, 3:]))
    creep_cm, creep_deg = _distance(p, R, *settled)
    assert drift_cm.max() < DROP_CM, drift_cm.round(2)
    assert drift_cm.mean() < 0.6 and drift_deg.mean() < 5.0, (drift_cm.round(3), drift_deg.round(2))
    assert creep_cm.mean() < 0.15 and creep_deg.mean() < 2.0, (creep_cm.round(3), creep_deg.round(2))


@pytest.mark.skipif(not TEST_LIBRARY.exists(), reason=NO_LIBRARY)
def test_library_grasps_follow_gentle_wrist():
    """Drops under a gentle wrist motion (ruling P3-e): 16 library grasps (seed 0's draw, as above), the wrist action a
    smooth sinusoid on each of its six axes (amplitude 0.3, 0.5-1.5 Hz, random phases: at most 9 mm and 1 deg per
    control step) for 2 s: at most 1 object drops (more than 5 cm from its grasp). Measured: none with the elliptic cone,
    4 of the 16 with the pyramidal cone at impratio 10. Ten seeded handfuls of 16: the elliptic cone dropped 3 of 160
    (at most 1 per handful), the pyramidal 23 (2 or more in 7 handfuls). A 1 s test would not tell them apart: 2 and 5
    of 160 had dropped by then."""
    env, oiw = _library_grasps(MOVE_OBJECTS)
    mrng = np.random.default_rng(99)
    phase = mrng.uniform(0.0, 2.0 * np.pi, (MOVE_OBJECTS, 6))
    freq = mrng.uniform(0.5, 1.5, (MOVE_OBJECTS, 6))  # Hz; 20 control steps per second
    act = np.zeros((MOVE_OBJECTS, E.NUM_ACTIONS))
    for t in range(1, MOVE_STEPS + 1):
        act[:, :6] = MOVE_AMPLITUDE * np.sin(2.0 * np.pi * freq * t / 20.0 + phase)
        s = env.step(act)
    assert not env.unstable().any()
    drift_cm, _ = _distance(*_in_hand(s), oiw[:, :3], nprot.quat_to_mat(oiw[:, 3:]))
    assert (drift_cm > DROP_CM).sum() <= 1, drift_cm.round(2)
