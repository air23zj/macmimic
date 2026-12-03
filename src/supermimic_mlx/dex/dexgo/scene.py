# SPDX-License-Identifier: Apache-2.0
"""DexGO's scene (arXiv 2611.36195, implemented from the paper's description): one MuJoCo model every world shares.

Wuji Hand 2 (dex.assets.hand2_spec: its kinematics, masses and collision geometry, with the reorient / pen-spin capsule
overlay and the pen-spin hand contact parameters) hangs on a free body ``wrist`` that a weld equality ``wrist_weld`` ties
to the mocap body ``wrist_target``; the hand's bodies are gravity-compensated, as if an arm held the wrist. Its 20
finger joints are position actuators with the paper's PD gains (stiffness 6.0 N m/rad, damping 0.14 N m s/rad) and
torque limit (2.0 N m), which replace Wuji's identified actuator model. One free body ``object`` carries one collision
geom; every object's mesh is a model asset, and assign_objects re-points the geom (type, mesh, size, bounds, pose,
friction) and sets the body's mass, inertia and centre of mass per world. A weld ``object_hold`` (world to object,
inactive) holds an object in place per world (hold_objects). 26 contact sensors (5 fingertips, the 20 finger links, the
palm) report each body's contact with the object: the number of contacts and their net force on the object.

qpos: wrist (7: position, quaternion wxyz) | 20 finger joints (thumb .. pinky, joint 1-4 each) | object (7); qvel likewise
(6 | 20 | 6). An object's mesh keeps its geometric centre at the body origin: MuJoCo recentres a mesh on its own
inertial frame when compiling, and the geom pose undoes that. The body's inertia is the uniform-density inertia of the
shape (about its own centroid, principal axes along the object axes), scaled to the object's mass and placed at the
object's centre of mass (objects.com), which is not the uniform-density centroid: an approximation.

After writing per-world model fields that mj_setConst reads (mass, CoM, ...), call this module's set_const rather than
Batch.set_const: the latter leaves a mesh object with the largest object's bounding radius (conservative, not exact).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .. import assets as A
from ..scene import MujocoOptions
from .objects import ObjectParams, com, mesh_vertices, primitive

TIMESTEP = 1.0 / 120.0
DECIMATION = 6  # physics steps per 20 Hz control step
# The elliptic friction cone at impratio 10 (MuJoCo's defaults: the pyramidal cone, impratio 1); ruling P3-e, a deviation
# from the spec's contact settings (the paper's PhysX holds a grasp without creep). MuJoCo's XML reference
# (option/impratio): impratio is the frictional-to-normal impedance ratio of elliptic cones, above 1 it hardens friction
# against slip, and high values are not recommended with pyramidal cones. Impratio 1 lets a held object creep (a centred
# fingertip pinch of a 22 cm, 0.22 kg rod turned 13-14 deg in 1.2 s with the wrist only lifting; 4 deg at impratio 10:
# ruling T4-a, which kept the pyramidal cone for its cost). Measured on test-split library grasps under a gentle wrist
# motion (a 0.5-1.5 Hz sinusoid, at most 9 mm and 1 deg per control step): 1.6 % of 184 dropped by 2 s, 19.0 % with the
# pyramidal cone. Held still, a grasp settles ~0.3 cm / 2.5 deg in the first control step (the library was settled under
# the pyramidal cone), then creeps about half as fast as with the pyramidal cone. The step costs ~3.1x the pyramidal
# one (docs/dexgo_hillclimb.md, "Elliptic cone (ruling P3-e)"). The grasp check keeps the library's pyramidal cone
# (grasps.CHECK_CONE).
IMPRATIO = 10.0
CONE = "elliptic"
OPTIONS = MujocoOptions(timestep=TIMESTEP, impratio=IMPRATIO, cone=CONE, iterations=10, ls_iterations=20)
# MuJoCo's noslip post-processor: off (ruling P3-e reverts ruling P3-c's 5 iterations). With the pyramidal cone it
# stopped a still grasp's creep but not a moving wrist's drops (22.8 % by 2 s under the motion above) and it ejected a
# few objects; with the elliptic cone it changed little (7.6 % dropped by 5 s, 8.7 % without) at ~1.35x the step cost.
# The option stays (build_model's noslip_iterations); the grasp check runs without it (grasps.CHECK_NOSLIP_ITERATIONS).
NOSLIP_ITERATIONS = 0
WORKSPACE_CENTRE = (0.0, 0.0, 1.0)
FINGER_KP, FINGER_KV, FINGER_TORQUE_LIMIT = 6.0, 0.14, 2.0
# The wrist weld (and object_hold): time constant 2 physics steps (MuJoCo's safe minimum), damping ratio 0.75, impedance
# 0.99. Measured (free hand, the target re-anchored on the measured pose each control step): a 3 cm target step along
# any axis is tracked to 97-98 % and a 0.06 rad step to 94-96 % in one control step, with no overshoot over the next
# three. Ratio 0.7 overshoots 0.1 %, ratio 1.0 reaches only 82 %; MuJoCo's default impedance (0.95) overshoots a
# rotation step by 13 % at ratio 0.7. It closes 45 % of a step in the first 8 ms physics step (~195 m/s^2 for 3 cm):
# env.DexGoEnv's wrist_track "ramp" moves the target over the control step instead, "soft" gives the wrist weld
# env.WRIST_SOFT_SOLREF (ruling P3-m); object_hold keeps this one.
WRIST_WELD_SOLREF = (2.0 * TIMESTEP, 0.75)
WRIST_WELD_SOLIMP = (0.99, 0.99, 0.001, 0.5, 2.0)
MAXHULLVERT = 64
# The object's qpos0: above the floor below the workspace centre, long axis along world x, local x down (so a hexagonal
# section lies on a flat and every plain object rests at half its thickness).
OBJECT_POS0 = (0.0, 0.0, 0.05)
OBJECT_QUAT0 = (np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0)
# Hand contact parameters: pen spin's (dex.assets.PEN_HAND2_CONTACT: priority 1, friction 0.7, condim 4). The object's
# geom has the same solref / solimp / condim at priority 2, so a hand-object (and floor-object) contact takes the
# object's per-world friction.
OBJECT_PRIORITY = 2
FINGER_JOINTS = tuple(f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5))
SENSOR_BODIES = {
    **{f"tip{f}": f"right_finger{f}_tip_sensor" for f in range(1, 6)},
    **{f"link{f}_{j}": f"right_finger{f}_link{j}" for f in range(1, 6) for j in range(1, 5)},
    "palm": "right_palm_link",
}
_CONTACT_FOUND_FORCE = (1 << 0) | (1 << 1)  # mjtConDataField: found, force
_REDUCE_NETFORCE = 3
CONTACT_DIM = 4  # found (number of contacts), net force (3, world frame)


@dataclass(frozen=True)
class ObjectFields:
    """One object's per-world model values, as MuJoCo compiles them."""

    geom_type: int
    geom_dataid: int
    geom_size: np.ndarray
    geom_aabb: np.ndarray
    geom_rbound: float
    geom_pos: np.ndarray
    geom_quat: np.ndarray
    friction: float
    mass: float
    inertia: np.ndarray
    ipos: np.ndarray


@dataclass(frozen=True)
class SceneIndex:
    """Ids and addresses in the DexGO model. contact_sensor_adr[key] slices sensordata: (found, fx, fy, fz)."""

    wrist_body: int
    wrist_qpos: np.ndarray  # (7,)
    wrist_dof: np.ndarray  # (6,)
    mocap_id: int
    wrist_eq: int
    finger_qpos: np.ndarray  # (20,)
    finger_dof: np.ndarray  # (20,)
    finger_act: np.ndarray  # (20,)
    object_body: int
    object_geom: int
    object_qpos: np.ndarray  # (7,)
    object_dof: np.ndarray  # (6,)
    object_hold_eq: int
    mesh_ids: dict[tuple[str, int], int]  # (split, oid) -> mesh id (train and test oids overlap)
    contact_sensor_adr: dict[str, slice]
    object_fields: dict[tuple[str, int], ObjectFields]


def _key(p: ObjectParams) -> tuple[str, int]:
    return (p.split, p.oid)


def _mesh_name(p: ObjectParams) -> str:
    return f"object_{p.split}_{p.oid}"


def _add_object_geom(body, p: ObjectParams, name: str = "") -> None:
    prim = primitive(p)
    if prim is None:
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=_mesh_name(p))
    else:
        body.add_geom(name=name, type=mujoco.mjtGeom(prim[0]), size=prim[1])


def _add_meshes(spec: mujoco.MjSpec, objects: list[ObjectParams]) -> None:
    for p in objects:
        verts = mesh_vertices(p)
        if verts is not None:
            spec.add_mesh(name=_mesh_name(p), uservert=verts.ravel(), maxhullvert=MAXHULLVERT)


def _object_fields(objects: list[ObjectParams]) -> dict[tuple[str, int], ObjectFields]:
    """Each object's compiled geom (a catalog model: one static body per object, uniform density) and its body's
    mass properties: mass and CoM from ObjectParams, the catalog's uniform-density inertia scaled to that mass."""
    spec = mujoco.MjSpec()
    _add_meshes(spec, objects)
    for p in objects:
        _add_object_geom(spec.worldbody.add_body(), p)
    m = spec.compile()
    out = {}
    for i, p in enumerate(objects):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[i + 1])
        R = R.reshape(3, 3)
        # about the centroid, in the object frame: diagonal (each section is symmetric about x, y and its axis)
        tensor = R @ np.diag(m.body_inertia[i + 1]) @ R.T
        g = m.body_geomadr[i + 1]
        out[_key(p)] = ObjectFields(
            geom_type=int(m.geom_type[g]), geom_dataid=-1, geom_size=m.geom_size[g].copy(),
            geom_aabb=m.geom_aabb[g].copy(), geom_rbound=float(m.geom_rbound[g]), geom_pos=m.geom_pos[g].copy(),
            geom_quat=m.geom_quat[g].copy(), friction=p.friction, mass=p.mass,
            inertia=np.diag(tensor) * (p.mass / float(m.body_mass[i + 1])), ipos=com(p),
        )  # fmt: skip
    return out


def _hand_spec() -> mujoco.MjSpec:
    """Hand 2 (palm root): capsule overlay, pen-spin contact parameters, the paper's PD gains and torque limit."""
    spec = A.apply_hand2_reorient_collision_overlay(A.hand2_spec())
    patterns = [re.compile(p) for p in A.PEN_HAND2_CONTACT_GEOMS]
    for g in spec.geoms:
        if any(p.search(g.name) for p in patterns):
            g.condim = A.PEN_HAND2_CONDIM
            g.priority, g.friction = A.PEN_HAND2_CONTACT["priority"], A.PEN_HAND2_CONTACT["friction"]
            g.solref, g.solimp = A.PEN_HAND2_CONTACT["solref"], A.PEN_HAND2_CONTACT["solimp"]
    if [a.target for a in spec.actuators] != list(FINGER_JOINTS):
        raise ValueError("Wuji Hand 2 actuator order differs from finger1 joint1 ... finger5 joint4")
    for act in spec.actuators:
        act.set_to_position(kp=FINGER_KP, kv=FINGER_KV)
        act.forcerange = (-FINGER_TORQUE_LIMIT, FINGER_TORQUE_LIMIT)
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        j = spec.joint(act.target)
        j.actfrcrange, j.actfrclimited = (-FINGER_TORQUE_LIMIT, FINGER_TORQUE_LIMIT), mujoco.mjtLimited.mjLIMITED_TRUE
    for body in spec.bodies[1:]:
        body.gravcomp = 1.0
    return spec


def _build_spec(objects: list[ObjectParams], first: ObjectFields) -> mujoco.MjSpec:
    """The scene spec; the object geom and body compile as objects[0] (whose mass properties are first)."""
    spec = mujoco.MjSpec()
    spec.modelname = "dexgo"
    spec.stat.meansize = 0.03
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0.0, 0.0, 0.05))
    _add_meshes(spec, objects)
    wrist = spec.worldbody.add_body(name="wrist", pos=WORKSPACE_CENTRE)
    # Massless, with its inertial frame set at its origin: left unset, the compiler puts a massless body's inertial
    # frame 1 m away (here at z = 2), the weld's constraint scaling (body_invweight0, read there) grows ~100x and the
    # weld tracks ~6x slower than its solref says.
    wrist.explicitinertial = True
    wrist.mass, wrist.ipos, wrist.inertia = 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    wrist.add_freejoint(name="wrist")
    spec.attach(_hand_spec(), prefix="", frame=wrist.add_frame())
    spec.worldbody.add_body(name="wrist_target", mocap=True, pos=WORKSPACE_CENTRE)
    spec.add_equality(name="wrist_weld", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="wrist",
                      name2="wrist_target", data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], solref=WRIST_WELD_SOLREF,
                      solimp=WRIST_WELD_SOLIMP)  # fmt: skip
    p = objects[0]
    obj = spec.worldbody.add_body(name="object", pos=OBJECT_POS0, quat=OBJECT_QUAT0)
    obj.add_freejoint(name="object")
    obj.simple = 0  # per-world inertia and CoM: never the diagonal-mass "simple" body
    obj.explicitinertial = True
    obj.mass, obj.ipos, obj.iquat, obj.inertia = first.mass, first.ipos, (1.0, 0.0, 0.0, 0.0), first.inertia
    _add_object_geom(obj, p, "object")
    g = obj.geoms[0]
    g.friction = (p.friction, *A.PEN_HAND2_CONTACT["friction"][1:])
    g.priority, g.condim = OBJECT_PRIORITY, A.PEN_HAND2_CONDIM
    g.solref, g.solimp = A.PEN_HAND2_CONTACT["solref"], A.PEN_HAND2_CONTACT["solimp"]
    # Held at OBJECT_POS0 / OBJECT_QUAT0 until hold_objects writes the pose to hold (eq_data[3:10]: the object's pose,
    # body1 being the world); as stiff as the wrist weld.
    spec.add_equality(name="object_hold", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="world",
                      name2="object", active=False, data=[0, 0, 0, *OBJECT_POS0, *OBJECT_QUAT0, 1, 0],
                      solref=WRIST_WELD_SOLREF, solimp=WRIST_WELD_SOLIMP)  # fmt: skip
    for key, body in SENSOR_BODIES.items():
        spec.add_sensor(name=f"object_contact_{key}", type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                        objname=body, reftype=mujoco.mjtObj.mjOBJ_BODY, refname="object",
                        intprm=[_CONTACT_FOUND_FORCE, _REDUCE_NETFORCE, 1])  # fmt: skip
    return spec


def build_model(objects: list[ObjectParams], noslip_iterations: int | None = None,
                cone: str | None = None) -> tuple[mujoco.MjModel, SceneIndex]:  # fmt: skip
    """The DexGO model with every object's mesh (the object compiles as objects[0]; assign_objects swaps it per world)
    and its index. Objects are keyed by (split, oid): a model may hold train and test objects together.
    noslip_iterations: MuJoCo's noslip iterations (None: NOSLIP_ITERATIONS); cone: the friction cone, "pyramidal" or
    "elliptic" (None: CONE)."""
    if not objects:
        raise ValueError("build_model needs at least one object")
    keys = [_key(p) for p in objects]
    if len(set(keys)) != len(keys):
        raise ValueError("objects must have distinct (split, oid)")
    fields = _object_fields(objects)
    m = _build_spec(objects, fields[keys[0]]).compile()
    (OPTIONS if cone is None else replace(OPTIONS, cone=cone)).apply(m)
    # not a MujocoOptions field: the released tasks' options stay as they are
    m.opt.noslip_iterations = NOSLIP_ITERATIONS if noslip_iterations is None else int(noslip_iterations)
    ob = m.body("object").id
    g = int(m.body_geomadr[ob])
    # the bounding radius a plain batch.set_const() leaves on a mesh object (see set_const): the largest object's
    m.geom_rbound[g] = max(f.geom_rbound for f in fields.values())
    mesh_ids = {_key(p): m.mesh(_mesh_name(p)).id for p in objects if mesh_vertices(p) is not None}
    fields = {k: replace(v, geom_dataid=mesh_ids.get(k, -1)) for k, v in fields.items()}

    def jnt(name):
        j = m.joint(name)
        return int(j.qposadr[0]), int(j.dofadr[0])

    wq, wd = jnt("wrist")
    oq, od = jnt("object")
    finger = [jnt(n) for n in FINGER_JOINTS]
    acts = [m.actuator(f"{n}_actuator").id for n in FINGER_JOINTS]
    sens = {}
    for key in SENSOR_BODIES:
        s = m.sensor(f"object_contact_{key}")
        if int(s.dim[0]) != CONTACT_DIM:
            raise ValueError(f"contact sensor {key}: dim {int(s.dim[0])}, expected {CONTACT_DIM}")
        sens[key] = slice(int(s.adr[0]), int(s.adr[0]) + CONTACT_DIM)
    index = SceneIndex(
        wrist_body=m.body("wrist").id, wrist_qpos=np.arange(wq, wq + 7), wrist_dof=np.arange(wd, wd + 6),
        mocap_id=int(m.body("wrist_target").mocapid[0]), wrist_eq=m.equality("wrist_weld").id,
        finger_qpos=np.array([q for q, _ in finger]), finger_dof=np.array([d for _, d in finger]),
        finger_act=np.array(acts), object_body=ob, object_geom=g, object_qpos=np.arange(oq, oq + 7),
        object_dof=np.arange(od, od + 6), object_hold_eq=m.equality("object_hold").id, mesh_ids=mesh_ids,
        contact_sensor_adr=sens, object_fields=fields,
    )  # fmt: skip
    return m, index


def assign_objects(batch, model: mujoco.MjModel, index: SceneIndex, world_ids: np.ndarray,
                   objects: list[ObjectParams]) -> None:  # fmt: skip
    """Give worlds world_ids the objects (one each, built into the model): the object geom's type, mesh, size, bounding
    box, pose and friction and the body's mass, inertia and CoM, then set_const for those worlds (the geom's bounding
    radius, the body's bounding volume, the frame flags, invweights and the other constants derived from them). Takes
    effect at the worlds' next call, from the object's current pose: reset or place it."""
    ids = np.asarray(world_ids, dtype=np.int64).reshape(-1)
    if len(ids) != len(objects):
        raise ValueError(f"{len(ids)} world ids for {len(objects)} objects")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("world ids must be distinct")
    if batch.model.ngeom != model.ngeom or batch.model.nbody != model.nbody:
        raise ValueError("the batch does not run this model")
    try:
        rows = [index.object_fields[_key(p)] for p in objects]
    except KeyError as e:
        raise KeyError(f"object {e.args[0]} was not built into this model (build_model's objects)") from None
    g, b = index.object_geom, index.object_body
    batch.expand("geom_type")[ids, g] = [r.geom_type for r in rows]
    batch.expand("geom_dataid")[ids, g] = [r.geom_dataid for r in rows]
    batch.expand("geom_size")[ids, g] = np.stack([r.geom_size for r in rows])
    batch.expand("geom_aabb")[ids, g] = np.stack([r.geom_aabb for r in rows])
    batch.expand("geom_pos")[ids, g] = np.stack([r.geom_pos for r in rows])
    batch.expand("geom_quat")[ids, g] = np.stack([r.geom_quat for r in rows])
    batch.expand("geom_friction")[ids, g, 0] = [r.friction for r in rows]
    batch.expand("body_mass")[ids, b] = [r.mass for r in rows]
    batch.expand("body_inertia")[ids, b] = np.stack([r.inertia for r in rows])
    batch.expand("body_ipos")[ids, b] = np.stack([r.ipos for r in rows])
    set_const(batch, index, ids)  # geom_rbound, bvh_aabb, the frame flags, invweights, ...


def set_const(batch, index: SceneIndex, world_ids: np.ndarray | None = None) -> None:
    """batch.set_const() for worlds world_ids (None: all), then the object geom's bounding radius where it is a mesh.

    mj_setConst recomputes a primitive geom's geom_rbound from its size but keeps a mesh geom's as it finds it, and the
    batch, which treats geom_rbound as an output only, hands it the shared model's value; a mesh's compiled radius is
    |geom_size|, restored here. A plain batch.set_const() leaves a mesh object with the model's radius, which
    build_model sets to the largest object's: conservative (contacts are never missed), not exact."""
    ids = np.arange(batch.nsim) if world_ids is None else np.unique(np.asarray(world_ids, dtype=np.int64))
    batch.set_const(None if world_ids is None else ids)
    g, m = index.object_geom, batch.model
    types, size = batch.expanded("geom_type"), batch.expanded("geom_size")
    types = np.full(len(ids), m.geom_type[g]) if types is None else types[ids, g]
    size = np.broadcast_to(m.geom_size[g], (len(ids), 3)) if size is None else size[ids, g]
    mesh = types == mujoco.mjtGeom.mjGEOM_MESH
    if mesh.any():
        batch.expand("geom_rbound")[ids[mesh], g] = np.linalg.norm(size[mesh], axis=-1)


def hold_objects(batch, index: SceneIndex, world_ids: np.ndarray, active: bool = True) -> None:
    """Weld the objects of worlds world_ids to the world at their current poses (active), or release them."""
    ids = np.sort(np.asarray(world_ids, dtype=np.int64).reshape(-1))
    e = index.object_hold_eq
    if active:
        q = batch.bind("qpos")[ids][:, index.object_qpos]
        data = batch.expand("eq_data")
        data[ids, e, 3:6] = q[:, :3]
        data[ids, e, 6:10] = q[:, 3:7] / np.linalg.norm(q[:, 3:7], axis=-1, keepdims=True)
    batch.bind("eq_active")[ids, e] = float(active)
