# SPDX-License-Identifier: Apache-2.0
# Scene assembly follows mjlab 1.6.0 (Copyright 2025, The mjlab Developers; Apache-2.0): Scene._add_entities, the
# fixed-base mocap wrapper (utils/spec.auto_wrap_fixed_base_mocap), Entity._add_initial_state_keyframe,
# ContactSensor.edit_spec and MujocoCfg.apply. The reorient sensor set and options follow wuji-mjlab 5fcc711
# (tasks/reorient/reorient_env_cfg.py, reorient_terms.build_reorient_sensors; Copyright 2026 Wuji Technology Co., Ltd.);
# the pen-spin scene, options and sensor follow the same commit's tasks/pen_spin (pen_spin_env_cfg.py,
# config/wuji_hand2/env_cfgs.py).
"""Dexterous-hand training scenes as plain MuJoCo models, equal to mjlab's compile of the upstream task scenes.

As in the humanoid port (supermimic_mlx.scene), the scene is built once with MjSpec and then simulated by
mujoco.batch; tests/test_dex_scene.py checks it field by field against mjlab's compile (tools/build_dex_scene_mjlab.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import assets as A


# ------------------------------------------------------------------ mjlab mechanics
@dataclass(frozen=True)
class MujocoOptions:
    """mjlab's MujocoCfg (its defaults); mjlab applies it to the compiled model when it creates the simulation, so
    an entity's own <option> never takes effect."""

    timestep: float = 0.002
    integrator: str = "implicitfast"
    impratio: float = 1.0
    cone: str = "pyramidal"
    jacobian: str = "auto"
    solver: str = "newton"
    iterations: int = 100
    tolerance: float = 1e-8
    ls_iterations: int = 50
    ls_tolerance: float = 0.01
    ccd_iterations: int = 50
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)

    def apply(self, m: mujoco.MjModel) -> None:
        o = m.opt
        o.jacobian = {"auto": mujoco.mjtJacobian.mjJAC_AUTO, "dense": mujoco.mjtJacobian.mjJAC_DENSE,
                      "sparse": mujoco.mjtJacobian.mjJAC_SPARSE}[self.jacobian]  # fmt: skip
        o.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[self.cone]
        o.integrator = {"euler": mujoco.mjtIntegrator.mjINT_EULER, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}[self.integrator]
        o.solver = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG, "pgs": mujoco.mjtSolver.mjSOL_PGS}[self.solver]
        o.timestep, o.impratio = self.timestep, self.impratio
        o.gravity[:] = self.gravity
        o.iterations, o.tolerance, o.ls_iterations, o.ls_tolerance = self.iterations, self.tolerance, self.ls_iterations, self.ls_tolerance
        o.ccd_iterations = self.ccd_iterations


@dataclass(frozen=True)
class Entity:
    """A scene entity: its spec builder and initial state (mjlab EntityCfg / InitialStateCfg)."""

    spec_fn: object
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    joint_pos: dict[str, float] | None = field(default_factory=lambda: {".*": 0.0})


def resolve_names(patterns, names) -> list[str]:
    """Names (in their own order) that fully match any pattern (mjlab resolve_matching_names, preserve_order=False)."""
    patterns = (patterns,) if isinstance(patterns, str) else tuple(patterns)
    out = [n for n in names if any(re.fullmatch(p, n) for p in patterns)]
    if not out:
        raise ValueError(f"{patterns} matched none of {list(names)}")
    return out


def _resolve_value(patterns: dict[str, float], name: str, default: float = 0.0) -> float:
    val = default
    for pat, v in patterns.items():
        if re.fullmatch(pat, name):
            val = v
    return val


def _build_entity(ent: Entity) -> mujoco.MjSpec:
    """Entity spec as mjlab builds it: a fixed-base entity wrapped in a mocap body, then the init_state keyframe and
    (fixed base) the root pose on the root body."""
    spec = ent.spec_fn()
    free = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
    if not free and not (len(spec.bodies) > 1 and spec.bodies[1].mocap):
        wrapper = mujoco.MjSpec()
        mocap = wrapper.worldbody.add_body(name="mocap_base", mocap=True)
        wrapper.attach(child=spec, prefix="", frame=mocap.add_frame())
        spec = wrapper
    joints = [j for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    qpos: list[float] = []
    if free:
        qpos += list(ent.pos) + list(ent.rot)
    jp = [_resolve_value(ent.joint_pos or {}, j.name) for j in joints]
    qpos += jp
    key = spec.add_key(name="init_state", qpos=qpos)
    if spec.actuators and joints:
        name_to_pos = {j.name: p for j, p in zip(joints, jp)}
        key.ctrl = np.array([name_to_pos.get(a.target, 0.0) for a in spec.actuators])
    if not free:
        root = spec.bodies[1]
        root.pos[:], root.quat[:] = ent.pos, ent.rot
    return spec


@dataclass(frozen=True)
class ContactSensor:
    """mjlab ContactSensorCfg: one MuJoCo contact sensor per (matched primary, field)."""

    name: str
    primary: tuple[str, object, str]  # (mode: geom | body | subtree, pattern(s), entity)
    secondary: tuple[str, str, str] | None = None
    fields: tuple[str, ...] = ("found",)
    reduce: str = "none"
    num_slots: int = 1


_DATA = {"found": 0, "force": 1, "torque": 2, "dist": 3, "pos": 4, "normal": 5, "tangent": 6}
_REDUCE = {"none": 0, "mindist": 1, "maxforce": 2, "netforce": 3}
_OBJ = {"geom": mujoco.mjtObj.mjOBJ_GEOM, "body": mujoco.mjtObj.mjOBJ_BODY, "subtree": mujoco.mjtObj.mjOBJ_XBODY}


def _entity_names(spec: mujoco.MjSpec, mode: str) -> list[str]:
    """An entity's geom / body names without the scene prefix the attach added (mjlab Entity.geom_names)."""
    if mode == "geom":
        return [g.name.split("/")[-1] for g in spec.geoms]
    return [b.name.split("/")[-1] for b in spec.bodies[1:]]


def add_contact_sensor(scene: mujoco.MjSpec, entities: dict[str, mujoco.MjSpec], s: ContactSensor) -> list[str]:
    mode, pattern, ent = s.primary
    prims = resolve_names(pattern, _entity_names(entities[ent], mode))
    ref = None
    if s.secondary is not None:
        smode, spattern, sent = s.secondary
        sname = spattern if smode == "subtree" else resolve_names(spattern, _entity_names(entities[sent], smode))[0]
        ref = (_OBJ[smode], f"{sent}/{sname}")
    names = []
    for prim in prims:
        for f in s.fields:
            kw = dict(name=f"{s.name}_{prim}_{f}", type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=_OBJ[mode], objname=f"{ent}/{prim}",
                      intprm=[1 << _DATA[f], _REDUCE[s.reduce], s.num_slots])  # fmt: skip
            if ref is not None:
                kw.update(reftype=ref[0], refname=ref[1])
            scene.add_sensor(**kw)
            names.append(kw["name"])
    return names


def assemble(entities: dict[str, Entity], sensors: tuple[ContactSensor, ...], extent: float | None = None) -> mujoco.MjSpec:
    """mjlab Scene: the scene defaults, a plane terrain, entities attached under '<name>/' with one merged keyframe,
    then the sensors."""
    scene = mujoco.MjSpec()
    scene.stat.meansize = 0.03
    if extent is not None:
        scene.stat.extent = extent
    scene.worldbody.add_body(name="terrain").add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
    built, key_qpos, key_ctrl = {}, [], []
    for name, ent in entities.items():
        spec = _build_entity(ent)
        built[name] = spec
        k = spec.keys[0]
        key_qpos.append(np.array(k.qpos)), key_ctrl.append(np.array(k.ctrl))
        spec.delete(k)
        scene.attach(spec, prefix=f"{name}/", frame=scene.worldbody.add_frame())
    scene.add_key(name="init_state", qpos=np.concatenate(key_qpos).tolist(), ctrl=np.concatenate(key_ctrl).tolist())
    for s in sensors:
        add_contact_sensor(scene, built, s)
    return scene


# ------------------------------------------------------------------ the reorient task scenes (wuji-mjlab)
HAND1_TIP_COLLISION_GEOMS = (".*_finger[1-5]_link4_col",)  # reorient_terms.py (make_reorient_env_cfg's defaults)
HAND1_TIP_CONTACT_BODY_NAMES = (".*_finger[1-5]_link4",)
HAND1_DISTAL_FINGER_OBJECT_BODY_NAMES = (".*_finger.*_link3", *HAND1_TIP_CONTACT_BODY_NAMES)
HAND2_TIP_COLLISION_GEOMS = (".*_finger[1-5]_link4_col", ".*_finger[1-5]_tip_sensor_col")
HAND2_TIP_CONTACT_BODY_NAMES = (".*_finger[1-5]_link4", ".*_finger[1-5]_tip_sensor")
HAND2_DISTAL_FINGER_OBJECT_BODY_NAMES = (".*_finger.*_link3", *HAND2_TIP_CONTACT_BODY_NAMES)
UNDESIRED_OBJECT_CONTACT_BODIES = (
    ".*_palm_link", ".*_finger1_link1", ".*_finger2_link1", ".*_finger2_link2", ".*_finger2_link3", ".*_finger3_link1",
    ".*_finger3_link2", ".*_finger3_link3", ".*_finger4_link1", ".*_finger4_link2", ".*_finger4_link3", ".*_finger5_link1",
    ".*_finger5_link2",
)  # fmt: skip

# MujocoCfg of the reorient task (make_reorient_env_cfg). Control: 2 substeps of 10 ms (50 Hz, Wuji's registered
# *_Reorient_50Hz tasks, which Dex-Supermimic's released checkpoints use); the 20 Hz config takes 5.
REORIENT_OPTIONS = MujocoOptions(timestep=0.01, iterations=10, ls_iterations=20)
REORIENT_DECIMATION = 2


def reorient_sensors(tip_collision_geoms, tip_contact_body_names, distal_finger_object_body_names,
                     palm_subtree_body: str = "right_palm_link") -> tuple[ContactSensor, ...]:  # fmt: skip
    """build_reorient_sensors."""
    cube_geom, cube_body = ("geom", "cube", "object"), ("body", "cube", "object")
    return (
        ContactSensor("tip_object_contact", ("geom", tip_collision_geoms, "robot"), cube_geom, ("found", "force"), "mindist"),
        ContactSensor("palm_object_contact", ("body", ".*_palm_link", "robot"), cube_body, ("force",), "netforce"),
        ContactSensor("palm_object_found", ("body", (".*_palm_link", ".*_finger.*_link[12]"), "robot"), cube_body, ("found",), "mindist"),
        ContactSensor("distal_finger_object_found", ("body", distal_finger_object_body_names, "robot"), cube_body, ("found",), "mindist"),
        ContactSensor("undesired_object_contact", ("body", UNDESIRED_OBJECT_CONTACT_BODIES, "robot"), cube_body, ("force",), "netforce"),
        ContactSensor("robot_contact", ("body", tip_contact_body_names, "robot"), None, ("force",), "netforce"),
        ContactSensor("finger_collision", ("geom", (".*finger.*_col",), "robot"), ("subtree", palm_subtree_body, "robot"),
                      ("found", "force"), "none"),
    )  # fmt: skip


@dataclass(frozen=True)
class ReorientSetup:
    """What differs between the hands' reorient tasks (wuji_hand/env_cfgs.py, wuji_hand2/env_cfgs.py): the hand and
    its initial state, the cube's, the contact sensors' geoms and bodies, the geoms of the per-geom randomization,
    the cage's up axis (the palm normal) and the reset pitch's pivot (None: about the root itself, mjlab's
    reset_root_state_uniform; Hand 2: about world Y through its mount)."""

    hand_spec: object
    root_pos: tuple[float, float, float]
    root_rot: tuple[float, float, float, float]
    joint_pos: dict[str, float]
    cube_pos: tuple[float, float, float]
    cube_rot: tuple[float, float, float, float]
    tip_collision_geoms: tuple[str, ...]
    tip_contact_body_names: tuple[str, ...]
    distal_finger_object_body_names: tuple[str, ...]
    soft_pad_geoms: tuple[str, ...]  # contact_params_palm_thumb
    finger_contact_param_geoms: tuple[str, ...]  # contact_params_fingers
    cage_up_axis: int
    pivot_in_root: tuple[float, float, float] | None


SETUPS = {
    "hand1-reorient": ReorientSetup(
        A.hand1_reorient_spec, A.REORIENT_HAND1_ROOT_POS, A.REORIENT_HAND1_ROOT_ROT, A.REORIENT_HAND1_JOINT_POS,
        A.REORIENT_HAND1_CUBE_INIT_POS, A.REORIENT_HAND1_CUBE_INIT_ROT, HAND1_TIP_COLLISION_GEOMS,
        HAND1_TIP_CONTACT_BODY_NAMES, HAND1_DISTAL_FINGER_OBJECT_BODY_NAMES,
        ("right_palm_collision", "right_finger1_link2_col", "right_finger1_link2_softbody_col", "right_finger1_link3_col",
         "right_finger1_link4_col"),
        (r".*finger[2-5]_link[2-4]_col",), A.REORIENT_HAND1_PALM_NORMAL_AXIS, None),
    "hand2-reorient": ReorientSetup(
        A.hand2_reorient_spec, A.REORIENT_HAND2_ROOT_POS, A.REORIENT_HAND2_ROOT_ROT, A.REORIENT_HAND2_JOINT_POS,
        A.REORIENT_HAND2_CUBE_INIT_POS, A.REORIENT_HAND2_CUBE_INIT_ROT, HAND2_TIP_COLLISION_GEOMS,
        HAND2_TIP_CONTACT_BODY_NAMES, HAND2_DISTAL_FINGER_OBJECT_BODY_NAMES,
        ("right_palm_collision", "right_finger1_link2_col", "right_finger1_link3_col", "right_finger1_link4_col",
         "right_finger1_tip_sensor_col"),
        (r".*finger[2-5]_link[2-4]_col", r".*finger[2-5]_tip_sensor_col"), A.REORIENT_HAND2_PALM_NORMAL_AXIS,
        A.REORIENT_HAND2_MOUNT_POS),
}  # fmt: skip
TASKS = tuple(SETUPS)


def reorient_spec(task: str = "hand2-reorient") -> mujoco.MjSpec:
    """A reorient scene (wuji_hand_reorient_env_cfg / wuji_hand2_reorient_env_cfg): the hand with its rig, and the cube."""
    s = SETUPS[task]
    entities = {
        "robot": Entity(s.hand_spec, s.root_pos, s.root_rot, s.joint_pos),
        "object": Entity(A.cube_spec, s.cube_pos, s.cube_rot, None),
    }
    return assemble(entities, reorient_sensors(s.tip_collision_geoms, s.tip_contact_body_names,
                                               s.distal_finger_object_body_names), extent=0.8)  # fmt: skip


def hand2_reorient_spec() -> mujoco.MjSpec:
    return reorient_spec("hand2-reorient")


# ------------------------------------------------------------------ the pen-spin task scene (wuji-mjlab)
# MujocoCfg of pen spin: 4 substeps of 5 ms (50 Hz, one clip frame per step); nconmax / njmax are mjlab's buffer sizes
# (A.PEN_NCONMAX / A.PEN_NJMAX), set on the spec as the model holds no such field.
PEN_OPTIONS = MujocoOptions(timestep=0.005, iterations=10, ls_iterations=20, impratio=2.0)
PEN_DECIMATION = 4


def pen_sensors() -> tuple[ContactSensor, ...]:
    """The task's one sensor: every finger collision geom (found) against the palm subtree."""
    return (ContactSensor("finger_collision", ("geom", (r"^right_finger[1-5]_(link[1-4]|tip_sensor)_col$",), "robot"),
                          ("subtree", "right_palm_link", "robot"), ("found",), "none"),)  # fmt: skip


def pen_spin_spec() -> mujoco.MjSpec:
    """The pen-spin scene: the pen (entity 'object', as the mjlab scene lists it first), and Hand 2 on its fixed mount."""
    entities = {
        "object": Entity(A.pen_spec, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), None),
        "robot": Entity(A.hand2_pen_spec, A.PEN_MOUNT_POS, A.PEN_MOUNT_QUAT, {".*": 0.0}),
    }
    spec = assemble(entities, pen_sensors())
    spec.nconmax, spec.njmax = A.PEN_NCONMAX, A.PEN_NJMAX
    return spec


def build_model(task: str = "hand2-reorient", options: MujocoOptions | None = None, exact_com: bool = False) -> mujoco.MjModel:
    """The task's compiled model with its solver options. exact_com: compile the cube as a general (not "simple")
    body, so the randomized centre-of-mass offset couples its translation and rotation as rigid-body physics does;
    off by default because upstream's simulator (MuJoCo Warp) keeps the simple body's diagonal mass matrix and so
    drops that coupling (see supermimic_mlx.dex.events), and the baseline reproduces upstream."""
    if task == "hand2-pen-spin":
        spec = pen_spin_spec()
        if exact_com:
            spec.body("object/cube").simple = 0
        m = spec.compile()
        (options or PEN_OPTIONS).apply(m)
        return m
    if task not in SETUPS:
        raise NotImplementedError(task)
    spec = reorient_spec(task)
    if exact_com:
        spec.body("object/cube").simple = 0
    m = spec.compile()
    (options or REORIENT_OPTIONS).apply(m)
    return m
