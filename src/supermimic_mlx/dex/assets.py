# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
# Modifications Copyright 2026 the supermimic-mlx authors: ported from wuji-mjlab 5fcc711
# (src/wuji_mjlab/assets/robots/wuji_hand2/wuji_hand2_cfg.py, tasks/reorient/config/wuji_hand2/hand2_constants.py,
# assets/robots/wuji_hand/wuji_hand_cfg.py, tasks/reorient/reorient_constants.py, tasks/reorient/config/wuji_hand/
# env_cfgs.py, assets/objects/inhand_object/object_cfg.py) to plain MuJoCo: the mjlab EntityCfg wrappers are replaced
# by the MjSpec builders below and supermimic_mlx.dex.scene; the spec edits themselves are unchanged.
"""Wuji Hand 1, Hand 2 and the in-hand cube as MjSpecs, as Wuji's reorient task builds them.

Assets come from tools/download_dex_assets.sh (data/dex/): the hands' MJCFs and meshes of wuji-description (MIT) and
Wuji's cube, pen, textures and calibration jig (Apache-2.0).
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("SUPERMIMIC_DATA", REPO / "data")) / "dex"
WUJI_DESCRIPTION_DIR = DATA_DIR / "wuji-description"
WUJI_MJLAB_ASSETS = DATA_DIR / "wuji-mjlab"
WUJI_HAND2_DESCRIPTION_DIR = WUJI_DESCRIPTION_DIR / "hand2" / "hand2_2" / "body"
WUJI_HAND1_DESCRIPTION_DIR = WUJI_DESCRIPTION_DIR / "hand" / "body-with-soft"
WUJI_HAND2_JIG_TABLE_MESH = WUJI_MJLAB_ASSETS / "robots" / "wuji_hand2" / "meshes" / "right" / "jig_table.STL"
INHAND_OBJECT_XML = WUJI_MJLAB_ASSETS / "objects" / "inhand_object" / "xmls" / "cube.xml"
PEN_XML = WUJI_MJLAB_ASSETS / "objects" / "aruco_pen250" / "xmls" / "pen_tracking.xml"

# ------------------------------------------------------------------ Hand 2 (wuji_hand2_cfg.py)
_DROPPED_SENSORS = ("r_wrist_imu_acc", "r_wrist_imu_gyro")
_FINGERS = {"thumb": 1, "index_finger": 2, "middle_finger": 3, "ring_finger": 4, "pinky": 5}
_BODY_PARTS = {"proximal": "link1", "proximal_abd": "link2", "middle": "link3", "distal": "link4", "tip_sensor_frame": "tip_sensor"}
_JOINTS = {
    "thumb": ("cmc_flex", "cmc_abd", "mcp", "ip"),
    "index_finger": ("mcp_flex", "mcp_abd", "pip", "dip"),
    "middle_finger": ("mcp_flex", "mcp_abd", "pip", "dip"),
    "ring_finger": ("mcp_flex", "mcp_abd", "pip", "dip"),
    "pinky": ("mcp_flex", "mcp_abd", "pip", "dip"),
}
_ACTUATOR_PREFIX = {"thumb": "TH", "index_finger": "FF", "middle_finger": "MF", "ring_finger": "RF", "pinky": "LF"}


def _task_names() -> dict[str, dict[str, str]]:
    """WUJI_HAND2_TASK_NAMES (same table, generated): upstream r_* names -> right_finger{1-5}_* task names."""
    body = {"r_wrist": "right_palm_link", "r_mount": "right_mount"}
    joint, site, actuator = {}, {"r_wrist_imu_frame": "right_wrist_imu_frame"}, {}
    for f, i in _FINGERS.items():
        for part, task in _BODY_PARTS.items():
            body[f"r_{f}_{part}"] = f"right_finger{i}_{task}"
        for k, j in enumerate(_JOINTS[f]):
            joint[f"r_{f}_{j}"] = f"right_finger{i}_joint{k + 1}"
            actuator[f"r_{_ACTUATOR_PREFIX[f]}J{k}"] = f"right_finger{i}_joint{k + 1}_actuator"
        site[f"r_{f}_tip"] = f"right_finger{i}_tip"
    collision = {b: f"{t}_col" for b, t in body.items()}
    collision["r_wrist"], collision["r_mount"] = "right_palm_collision", "right_mount_collision"
    return {
        "model": {"wujihand2_2-right": "wujihand2-right-mjlab"},
        "body": body,
        "joint": joint,
        "site": site,
        "actuator": actuator,
        "mesh": {b: b for b in body},
        "material": {m: m for m in ("matte_black", "metal_silver", "sensor_pad")},
        "collision_geom": collision,
    }


WUJI_HAND2_TASK_NAMES = _task_names()
_RENAMED = ("body", "joint", "site", "actuator", "mesh", "material")
_UNCOVERED = ("sensors", "tendons", "equalities", "pairs", "cameras", "lights", "textures", "hfields", "skins", "flexes",
              "keys", "numerics", "texts", "tuples", "frames", "plugins")  # fmt: skip


def _require_bijection(kind: str, present: list[str], table: dict[str, str]) -> None:
    targets = list(table.values())
    if sorted(present) != sorted(table) or len(set(targets)) != len(targets):
        raise ValueError(f"Wuji Hand 2 {kind} names disagree with the task-name table: "
                         f"unmapped={sorted(set(present) - set(table))} absent={sorted(set(table) - set(present))}")  # fmt: skip


def _apply_task_names(spec: mujoco.MjSpec, names: dict[str, dict[str, str]]) -> mujoco.MjSpec:
    uncovered = [kind for kind in _UNCOVERED if getattr(spec, kind)]
    if uncovered:
        raise ValueError(f"Wuji Hand 2 MJCF has {uncovered}; the task-name table does not cover them")
    bodies = [body for body in spec.bodies if body.name != "world"]
    elements = {"body": bodies, "joint": list(spec.joints), "site": list(spec.sites), "actuator": list(spec.actuators),
                "mesh": list(spec.meshes), "material": list(spec.materials)}  # fmt: skip
    _require_bijection("model", [spec.modelname], names["model"])
    for kind in _RENAMED:
        _require_bijection(kind, [e.name for e in elements[kind]], names[kind])
    _require_bijection("collision_geom", [b.name for b in bodies], names["collision_geom"])
    if any(geom.name for geom in spec.geoms):
        raise ValueError("Wuji Hand 2 upstream geoms are expected to be unnamed")
    collision_geoms = []
    for body in bodies:
        collidable = [g for g in body.geoms if g.contype or g.conaffinity]
        if len(collidable) != 1:
            raise ValueError(f"Wuji Hand 2 body {body.name!r} has {len(collidable)} collidable geoms; expected 1")
        collision_geoms.append((collidable[0], names["collision_geom"][body.name]))
    for act in spec.actuators:
        if act.trntype != mujoco.mjtTrn.mjTRN_JOINT or act.refsite or act.slidersite:
            raise ValueError(f"Wuji Hand 2 actuator {act.name!r} is not a plain joint actuator")
        act.target = names["joint"][act.target]
    for ex in spec.excludes:
        ex.bodyname1, ex.bodyname2 = names["body"][ex.bodyname1], names["body"][ex.bodyname2]
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            geom.meshname = names["mesh"][geom.meshname]
        if geom.material:
            geom.material = names["material"][geom.material]
    spec.modelname = names["model"][spec.modelname]
    for kind in _RENAMED:
        for e in elements[kind]:
            e.name = names[kind][e.name]
    for geom, name in collision_geoms:
        geom.name = name
    return spec


def _palm_rooted_xml(xml_path: Path) -> str:
    """The upstream MJCF with the palm as root and the mount as its child."""
    root = ET.parse(xml_path).getroot()
    worldbody = root.find("worldbody")
    if worldbody is None or [(e.tag, e.get("name")) for e in worldbody] != [("body", "r_mount")]:
        raise ValueError(f"{xml_path}: expected the worldbody to hold only body 'r_mount'")
    mount = worldbody[0]
    palms = [e for e in mount if e.tag == "body"]
    if ([p.get("name") for p in palms] != ["r_wrist"] or set(mount.attrib) != {"name"}
            or any(e.tag not in ("inertial", "geom", "body") for e in mount) or not set(palms[0].attrib) <= {"name", "pos", "quat"}):  # fmt: skip
        raise ValueError(f"{xml_path}: expected 'r_mount' at the origin holding only geoms and body 'r_wrist'")
    palm = palms[0]
    pos = np.array(palm.attrib.pop("pos", "0 0 0").split(), dtype=np.float64)
    quat = np.array(palm.attrib.pop("quat", "1 0 0 0").split(), dtype=np.float64)
    mount_pos, mount_quat = np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(mount_pos, mount_quat, pos, quat / np.linalg.norm(quat))
    mount.remove(palm)
    worldbody.remove(mount)
    mount.set("pos", " ".join(repr(float(v)) for v in mount_pos))
    mount.set("quat", " ".join(repr(float(v)) for v in mount_quat))
    palm.append(mount)
    worldbody.append(palm)
    return ET.tostring(root, encoding="unicode")


def hand2_spec(hand_side: str = "right") -> mujoco.MjSpec:
    """Wuji Hand 2 rooted at the palm, IMU sensors dropped, task names (wuji_hand2_cfg._get_spec)."""
    if hand_side != "right":
        raise ValueError(f"Unsupported hand_side {hand_side!r}. Only 'right' is supported.")
    xml_path = WUJI_HAND2_DESCRIPTION_DIR / "mjcf" / f"{hand_side}.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"{xml_path} missing: run tools/download_dex_assets.sh")
    spec = mujoco.MjSpec.from_string(_palm_rooted_xml(xml_path))
    spec.modelfiledir = str(xml_path.parent)
    sensors = list(spec.sensors)
    if sorted(s.name for s in sensors) != sorted(_DROPPED_SENSORS):
        raise ValueError(f"Wuji Hand 2 sensors {sorted(s.name for s in sensors)} differ from {sorted(_DROPPED_SENSORS)}")
    for s in sensors:
        spec.delete(s)
    mesh_root = (xml_path.parent / spec.meshdir).resolve()
    assets = {}
    for f in list(mesh_root.glob("*.STL")) + list(mesh_root.glob("*.stl")):
        if f.is_file():
            assets[f"{spec.meshdir}/{f.name}" if spec.meshdir else f.name] = f.read_bytes()
    spec.assets = assets
    return _apply_task_names(spec, WUJI_HAND2_TASK_NAMES)


# Default joint pose of the Hand 2 entity (get_wuji_hand2_cfg); the reorient task replaces it.
HAND2_JOINT_POS: dict[str, float] = {
    ".*_finger1_joint1": 0.30, ".*_finger1_joint2": -0.60, ".*_finger1_joint3": 0.50, ".*_finger1_joint4": 0.40,
    ".*_finger[2-5]_joint1": 0.50, ".*_finger[2-5]_joint2": 0.0, ".*_finger[2-5]_joint3": 0.60, ".*_finger[2-5]_joint4": 0.30,
}  # fmt: skip
SOFT_JOINT_POS_LIMIT_FACTOR = 0.9

# ------------------------------------------------------------------ reorient task (hand2_constants.py)
REORIENT_HAND2_PALM_NORMAL_AXIS = 1
REORIENT_HAND2_ROOT_POS = (-0.0284999, 0.00300004, 0.500250158)
REORIENT_HAND2_ROOT_ROT = (0.5, 0.5, 0.5, 0.5)
REORIENT_HAND2_MOUNT_POS = (-0.0030000041, -0.000250110803, 0.0285)  # calibrated mount frame, in the palm frame
REORIENT_HAND2_MOUNT_ROT = (1.0, 0.0, 0.0, -0.0000081995)
REORIENT_HAND2_TAG_POS = (0.0, 0.037408, 0.034737)
REORIENT_HAND2_TAG_ROT = (0.5, -0.5, -0.5, -0.5)
REORIENT_HAND2_JIG_POS = (0.0, -0.1062088, 0.0178309)
REORIENT_HAND2_JIG_ROT = (0.541668573, -0.454527399, 0.454527399, 0.541668573)
HAND2_REORIENT_GEOM_DEFAULTS = {"group": 3, "friction": (0.7, 0.005, 0.0001), "solref": (0.02, 1.5),
                                "solimp": (0.9, 0.95, 0.001, 0.5, 2.0), "priority": 1}  # fmt: skip
HAND2_REORIENT_ACTUATOR_GAINS = {  # joint: (kp, kv), measured for the reorient task
    "right_finger1_joint1": (1.354985, 0.04769), "right_finger1_joint2": (2.198821, 0.062838),
    "right_finger1_joint3": (0.886467, 0.027982), "right_finger1_joint4": (0.654026, 0.020457),
    "right_finger2_joint1": (1.345207, 0.047402), "right_finger2_joint2": (0.88946, 0.027239),
    "right_finger2_joint3": (0.779361, 0.024489), "right_finger2_joint4": (0.656424, 0.020508),
    "right_finger3_joint1": (1.299313, 0.045699), "right_finger3_joint2": (0.942641, 0.027846),
    "right_finger3_joint3": (0.73725, 0.023408), "right_finger3_joint4": (0.710314, 0.022366),
    "right_finger4_joint1": (1.276892, 0.046209), "right_finger4_joint2": (1.013334, 0.028704),
    "right_finger4_joint3": (0.859159, 0.027436), "right_finger4_joint4": (0.648064, 0.020448),
    "right_finger5_joint1": (1.102915, 0.043816), "right_finger5_joint2": (0.910201, 0.026593),
    "right_finger5_joint3": (0.861968, 0.027476), "right_finger5_joint4": (0.656704, 0.020611),
}  # fmt: skip
HAND2_REORIENT_ACTUATOR_FORCE_LIMITS = {
    "right_finger1_joint1": 1.02, "right_finger1_joint2": 0.83, "right_finger1_joint3": 0.35, "right_finger1_joint4": 0.21,
    "right_finger2_joint1": 1.05, "right_finger2_joint2": 0.38, "right_finger2_joint3": 0.31, "right_finger2_joint4": 0.30,
    "right_finger3_joint1": 1.06, "right_finger3_joint2": 0.39, "right_finger3_joint3": 0.32, "right_finger3_joint4": 0.29,
    "right_finger4_joint1": 1.02, "right_finger4_joint2": 0.41, "right_finger4_joint3": 0.28, "right_finger4_joint4": 0.30,
    "right_finger5_joint1": 0.87, "right_finger5_joint2": 0.36, "right_finger5_joint3": 0.28, "right_finger5_joint4": 0.30,
}  # fmt: skip
_CAP_L1 = ((2.0003946e-20, -0.0012000001, -0.00087331082, -7.5588199e-19, -0.0012000001, -0.01354449), 0.009388893)
_CAP_L2 = ((1.43177e-05, 1.68479e-07, -0.003500009, -3.205759e-06, 1.684791e-07, -0.03710302), 0.007507256)
_CAP_L3 = ((-1.805026e-18, -1.1052597e-34, -0.029478312, 2.1212593e-21, 1.2988967e-37, 3.4642794e-05), 0.00801817)
HAND2_REORIENT_CAPSULES = {  # body: (fromto, radius) replacing its collision mesh
    "right_finger1_link1": ((0.0001600994, -0.0025818024, -0.001025414, 0.0010229472, 0.00022010189, -0.014007877), 0.008326602),
    "right_finger1_link2": ((1.549657e-06, -3.15346e-06, -0.03143319, 1.556016e-06, -3.148208e-06, -0.004805587), 0.00874906),
    "right_finger1_link3": ((-5.1675061e-05, -9.0148385e-07, -0.034401508, -5.1675061e-05, -9.0148385e-07, -0.00053389498), 0.008768497),
    "right_finger2_link1": _CAP_L1, "right_finger2_link2": _CAP_L2, "right_finger2_link3": _CAP_L3,
    "right_finger3_link1": _CAP_L1, "right_finger3_link2": _CAP_L2, "right_finger3_link3": _CAP_L3,
    "right_finger4_link1": _CAP_L1, "right_finger4_link2": _CAP_L2, "right_finger4_link3": _CAP_L3,
    "right_finger5_link1": ((2.0003975e-20, -0.0012000005, -0.00087331082, -7.5588196e-19, -0.0012000005, -0.01354449), 0.009407771),
    "right_finger5_link2": ((-2.479326e-08, 9.787299e-07, -0.03333651, -2.479326e-08, 9.787299e-07, -0.003263492), 0.007500022),
    "right_finger5_link3": ((-1.6782627e-18, -1.0276395e-34, -0.02740811, -2.177578e-21, -1.333382e-37, -3.5562547e-05), 0.008049908),
}  # fmt: skip
REORIENT_HAND2_JOINT_POS: dict[str, float] = {  # cage pose (finger1 = thumb ... finger5 = pinky; joint2 = abduction)
    ".*_finger1_joint1": 0.8, ".*_finger1_joint2": -0.3, ".*_finger1_joint3": 0.5, ".*_finger1_joint4": 0.4,
    ".*_finger2_joint1": 0.45, ".*_finger2_joint2": -0.15, ".*_finger2_joint3": 0.8, ".*_finger2_joint4": 0.5,
    ".*_finger3_joint1": 0.45, ".*_finger3_joint2": 0.0, ".*_finger3_joint3": 0.9, ".*_finger3_joint4": 0.3,
    ".*_finger4_joint1": 0.6, ".*_finger4_joint2": 0.15, ".*_finger4_joint3": 1.1, ".*_finger4_joint4": 0.2,
    ".*_finger5_joint1": 1.2, ".*_finger5_joint2": 0.2, ".*_finger5_joint3": 0.8, ".*_finger5_joint4": 0.4,
}  # fmt: skip
REORIENT_HAND2_CUBE_INIT_POS = (-0.108, 0.0072, 0.5616)
REORIENT_HAND2_CUBE_INIT_ROT = (1.0, 0.0, 0.0, 0.0)


def apply_hand2_reorient_actuator_gains(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    acts = {a.name: a for a in spec.actuators}
    for joint_name, (kp, kv) in HAND2_REORIENT_ACTUATOR_GAINS.items():
        acts[f"{joint_name}_actuator"].set_to_position(kp=kp, kv=kv)
    return spec


def apply_hand2_reorient_force_limits(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Joint actuator force limits must match the actuator limits, or they clip the torque before the actuator does."""
    acts = {a.name: a for a in spec.actuators}
    for joint_name, limit in HAND2_REORIENT_ACTUATOR_FORCE_LIMITS.items():
        a = acts[f"{joint_name}_actuator"]
        a.forcerange = [-limit, limit]
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        j = spec.joint(joint_name)
        j.actfrcrange = [-limit, limit]
        j.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
    return spec


def apply_hand2_reorient_collision_overlay(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Finger link 1-3 collision meshes -> capsules (link 1 capsules do not collide); one exclude; the mount off."""
    meshes = {g.name: g for g in spec.geoms}
    for body_name, (fromto, radius) in HAND2_REORIENT_CAPSULES.items():
        name = f"{body_name}_col"
        mesh = meshes[name]
        mesh.name, mesh.contype, mesh.conaffinity = f"{name}_mesh_disabled", 0, 0
        enabled = int(body_name[-1]) != 1
        spec.body(body_name).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=fromto, size=(radius, 0.0, 0.0),
                                      contype=int(enabled), conaffinity=int(enabled), group=3, density=0)  # fmt: skip
    while spec.excludes:
        spec.delete(spec.excludes[0])
    spec.add_exclude(bodyname1="right_finger1_link2", bodyname2="right_palm_link")
    mount = spec.geom("right_mount_collision")
    mount.contype, mount.conaffinity = 0, 0
    return spec


def add_frame_axes(body, *, half_length=0.03, half_width=0.0015, origin_radius=0.0035) -> None:
    """Visual-only XYZ axes on a body frame."""
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(origin_radius, 0.0, 0.0), rgba=(1.0, 1.0, 0.0, 1.0),
                  contype=0, conaffinity=0, group=1, density=0)  # fmt: skip
    for axis, rgba in ((0, (1.0, 0.0, 0.0, 1.0)), (1, (0.0, 1.0, 0.0, 1.0)), (2, (0.0, 0.0, 1.0, 1.0))):
        size, pos = [half_width] * 3, [0.0] * 3
        size[axis], pos[axis] = half_length, half_length
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgba, contype=0, conaffinity=0, group=1, density=0)


def _in_mount(mount, pos, quat):
    """A pose given in the calibrated mount frame, expressed in the mount body."""
    palm_to_body = np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(*palm_to_body, mount.pos, mount.quat / np.linalg.norm(mount.quat))
    calibrated = np.zeros(3), np.zeros(4)
    mujoco.mju_mulPose(*calibrated, np.asarray(REORIENT_HAND2_MOUNT_POS, dtype=np.float64),
                       np.asarray(REORIENT_HAND2_MOUNT_ROT, dtype=np.float64), np.asarray(pos, dtype=np.float64),
                       np.asarray(quat, dtype=np.float64))  # fmt: skip
    out = np.zeros(3), np.zeros(4)
    mujoco.mju_mulPose(*out, *palm_to_body, *calibrated)
    return out


def inject_hand2_reorient_rig(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """The calibration jig (visual) and the wrist tag frame on the Hand 2 mount."""
    filename = WUJI_HAND2_JIG_TABLE_MESH.name
    spec.add_mesh(name="jig_table", content_type="model/stl", file=filename)
    key = f"{spec.meshdir}/{filename}" if spec.meshdir else filename
    spec.assets = {**spec.assets, key: WUJI_HAND2_JIG_TABLE_MESH.read_bytes()}
    mount = spec.body("right_mount")
    jig_pos, jig_quat = _in_mount(mount, REORIENT_HAND2_JIG_POS, REORIENT_HAND2_JIG_ROT)
    mount.add_geom(name="jig_table_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="jig_table", pos=jig_pos, quat=jig_quat,
                   contype=0, conaffinity=0, group=1, density=0, rgba=(0.35, 0.55, 0.9, 0.55))  # fmt: skip
    tag_pos, tag_quat = _in_mount(mount, REORIENT_HAND2_TAG_POS, REORIENT_HAND2_TAG_ROT)
    tag = mount.add_body(name="right_wrist_tag_frame", pos=tag_pos, quat=tag_quat)
    tag.add_site(name="right_wrist_tag", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.0252, 0.0252, 0.0006), rgba=(1.0, 0.9, 0.0, 0.5), group=1)
    add_frame_axes(tag)
    return spec


def apply_hand2_reorient_physics(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Contact defaults on every geom still at the MJCF default, tip sites hidden, and solver options (which mjlab's
    scene attach does not propagate: the task's MujocoCfg sets the options that run; see supermimic_mlx.dex.scene)."""
    d = spec.default.geom
    for g in spec.geoms:
        if g.group == d.group:
            g.group = HAND2_REORIENT_GEOM_DEFAULTS["group"]
        if (g.friction == d.friction).all():
            g.friction = HAND2_REORIENT_GEOM_DEFAULTS["friction"]
        if (g.solref == d.solref).all():
            g.solref = HAND2_REORIENT_GEOM_DEFAULTS["solref"]
        if (g.solimp == d.solimp).all():
            g.solimp = HAND2_REORIENT_GEOM_DEFAULTS["solimp"]
        if g.priority == d.priority:
            g.priority = HAND2_REORIENT_GEOM_DEFAULTS["priority"]
    for finger in range(1, 6):
        spec.site(f"right_finger{finger}_tip").group = 4
    o = spec.option
    o.timestep, o.integrator, o.iterations, o.ls_iterations = 0.01, mujoco.mjtIntegrator.mjINT_EULER, 5, 8
    o.jacobian, o.tolerance, o.disableflags = mujoco.mjtJacobian.mjJAC_AUTO, 1e-8, int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    return spec


def hand2_reorient_spec() -> mujoco.MjSpec:
    """The Hand 2 with the reorient rig, collision overlay, contact defaults, measured gains and force limits
    (get_hand2_reorient_spec)."""
    spec = inject_hand2_reorient_rig(hand2_spec())
    spec = apply_hand2_reorient_collision_overlay(spec)
    spec = apply_hand2_reorient_physics(spec)
    spec = apply_hand2_reorient_actuator_gains(spec)
    return apply_hand2_reorient_force_limits(spec)


# ------------------------------------------------------------------ Hand 1 (wuji_hand_cfg.py, reorient_constants.py)
_HAND1_UPSTREAM_MODEL, _HAND1_TASK_MODEL = "wujihand-right", "wujihand-right-mjlab"
_HAND1_COLLISION_GEOMS = (
    "right_palm_collision", "right_finger1_link2_col", "right_finger1_link2_softbody_col", "right_finger1_link3_col",
    "right_finger1_link4_col", *(f"right_finger{f}_link{link}_col" for f in range(2, 6) for link in (2, 3, 4)),
)  # fmt: skip
_HAND1_TIP_SITES = {  # fingertip sites on each distal link, in its body frame
    "right_finger1_link4": (0.00026399, -0.00020119, 0.032808), "right_finger2_link4": (-0.000749345, 0.0, 0.024),
    "right_finger3_link4": (-0.00075, 0.0, 0.024), "right_finger4_link4": (-0.000811164, 0.0, 0.0239995),
    "right_finger5_link4": (-0.000828016, 0.0, 0.0259994),
}  # fmt: skip
_HAND1_PALM_EXCLUDES = ("right_finger1_link1", "right_finger1_link2", "right_finger2_link2", "right_finger3_link2",
                        "right_finger4_link2", "right_finger5_link2")  # fmt: skip


def _apply_hand1_task_edits(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """wuji_hand_cfg._apply_task_edits: options, contact defaults, collision-geom names, tip sites, palm excludes."""
    if spec.modelname != _HAND1_UPSTREAM_MODEL or spec.sites or spec.excludes:
        raise ValueError(f"Wuji Hand 1 MJCF {spec.modelname!r} is not the upstream hand the task edits expect "
                         "(model name, no sites, no excludes)")  # fmt: skip
    spec.modelname = _HAND1_TASK_MODEL
    builtin = mujoco.MjSpec()
    o = spec.option
    o.jacobian, o.tolerance = builtin.option.jacobian, builtin.option.tolerance
    o.timestep, o.integrator, o.iterations, o.ls_iterations = 0.01, mujoco.mjtIntegrator.mjINT_EULER, 5, 8
    o.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    d = builtin.default.geom
    for geom in spec.geoms:  # contact defaults for every geom (the MJCF leaves them all at MuJoCo's)
        if (list(geom.friction) != list(d.friction) or list(geom.solref) != list(d.solref)
                or list(geom.solimp) != list(d.solimp) or geom.priority != d.priority):  # fmt: skip
            raise ValueError(f"Wuji Hand 1 geom on {geom.parent.name!r} sets its own contact")
        if geom.group == d.group:
            geom.group = 3
        geom.friction, geom.solref, geom.priority = (0.7, 0.005, 0.0001), (0.02, 1.5), 1
    for geom in spec.geoms:
        if not (geom.contype or geom.conaffinity):
            continue
        body = geom.parent.name
        if body == "right_palm_link":
            geom.name = "right_palm_collision"
        elif geom.meshname.endswith("_softbody_simplified"):
            geom.name = f"{body}_softbody_col"
        else:
            geom.name = f"{body}_col"
    named = sorted(g.name for g in spec.geoms if g.name)
    if named != sorted(_HAND1_COLLISION_GEOMS):
        raise ValueError(f"Wuji Hand 1 collision geoms {named} differ from {sorted(_HAND1_COLLISION_GEOMS)}")
    for body, pos in _HAND1_TIP_SITES.items():
        spec.body(body).add_site(name=f"{body.removesuffix('_link4')}_tip", pos=pos, group=4)
    for link in _HAND1_PALM_EXCLUDES:
        spec.add_exclude(bodyname1="right_palm_link", bodyname2=link)
    return spec


def hand1_spec(hand_side: str = "right") -> mujoco.MjSpec:
    """Wuji Hand 1 (the mesh-palm, softbody-thumb MJCF) with the task edits (wuji_hand_cfg._get_spec)."""
    if hand_side != "right":
        raise ValueError(f"Unsupported hand_side {hand_side!r}. Only 'right' is supported.")
    xml_path = WUJI_HAND1_DESCRIPTION_DIR / "mjcf" / f"{hand_side}_simplified.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"{xml_path} missing: run tools/download_dex_assets.sh")
    spec = mujoco.MjSpec.from_file(str(xml_path))
    mesh_dir = xml_path.parent / spec.meshdir
    spec.assets = {f"{spec.meshdir}/{m.file}" if spec.meshdir else m.file: (mesh_dir / m.file).read_bytes() for m in spec.meshes}
    return _apply_hand1_task_edits(spec)


REORIENT_HAND1_PALM_NORMAL_AXIS = 0
REORIENT_HAND1_ROOT_POS = (0.0, 0.0, 0.5)
REORIENT_HAND1_ROOT_ROT = (0.70710678, 0.0, -0.70710678, 0.0)  # the mount's R_y(-90 deg)
REORIENT_HAND1_TAG_POS = (0.0262, 0.0, -0.0563)  # the reorient tag is part of the task rig, on the palm
REORIENT_HAND1_TAG_ROT = (0.70710678, 0.0, 0.70710678, 0.0)
REORIENT_HAND1_CUBE_INIT_POS = (-0.0967, 0.0100, 0.5599)
REORIENT_HAND1_CUBE_INIT_ROT = (1.0, 0.0, 0.0, 0.0)
REORIENT_HAND1_JOINT_POS: dict[str, float] = {
    ".*_finger1_joint1": 0.8, ".*_finger1_joint2": -0.0215, ".*_finger1_joint3": 0.285, ".*_finger1_joint4": 0.582,
    ".*_finger2_joint1": 0.441, ".*_finger2_joint2": 0.163, ".*_finger2_joint3": 0.822, ".*_finger2_joint4": 0.494,
    ".*_finger3_joint1": 0.448, ".*_finger3_joint2": -0.0832, ".*_finger3_joint3": 0.883, ".*_finger3_joint4": 0.305,
    ".*_finger4_joint1": 0.594, ".*_finger4_joint2": -0.268, ".*_finger4_joint3": 1.13, ".*_finger4_joint4": 0.18,
    ".*_finger5_joint1": 1.2, ".*_finger5_joint2": -0.228, ".*_finger5_joint3": 0.794, ".*_finger5_joint4": 0.407,
}  # fmt: skip


def hand1_reorient_spec() -> mujoco.MjSpec:
    """The Hand 1 with its reorient wrist-tag site (wuji_hand/env_cfgs._get_reorient_spec); its actuators stay the
    MJCF's own."""
    spec = hand1_spec()
    spec.body("right_palm_link").add_site(name="right_wrist_tag", type=mujoco.mjtGeom.mjGEOM_BOX, pos=REORIENT_HAND1_TAG_POS,
                                          quat=REORIENT_HAND1_TAG_ROT, size=(0.0252, 0.0252, 0.0006),
                                          rgba=(1.0, 0.9, 0.0, 0.5), group=1)  # fmt: skip
    return spec


# ------------------------------------------------------------------ the in-hand cube (object_cfg.py)
CUBE_BASELINE_EDGE_M = 0.054
CUBE_BASELINE_MASS_KG = 0.120
CUBE_DENSITY = CUBE_BASELINE_MASS_KG / CUBE_BASELINE_EDGE_M**3


def cube_spec(edge_m: float | None = None) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(INHAND_OBJECT_XML))
    if edge_m is None:
        return spec
    half = edge_m / 2.0
    cube = next(g for g in spec.geoms if g.name == "cube")
    cube.size, cube.mass = [half, half, half], CUBE_DENSITY * edge_m**3
    next(g for g in spec.geoms if g.name == "cube_visual").size = [half, half, half]
    return spec


# ------------------------------------------------------------------ pen spin (pen_spin/config/wuji_hand2/hand2_constants.py)
PEN_MOUNT_POS = (-0.028110361960901435, 0.00300004, 0.4952974018391883)  # RIGHT_FIXED_WRIST_POSE_W: the palm on its mount
PEN_MOUNT_QUAT = (0.5416752204197018, 0.45451947767204376, 0.45451947767204376, 0.5416752204197018)
PEN_HAND2_CONTACT_GEOMS = (r"^right_finger[1-5]_(link[1-4]|tip_sensor)_col$", r"^right_palm_collision$")
PEN_HAND2_CONDIM = 4
PEN_HAND2_CONTACT = {"priority": 1, "friction": (0.7, 0.005, 0.0001), "solref": (0.02, 1.5), "solimp": (0.9, 0.95, 0.001, 0.5, 2.0)}
PEN_NCONMAX = 192
PEN_NJMAX = 4096
PEN_MASS_KG = 0.030
# The identified actuators: MIT gains kp 3 and kd (0.075, 0.07, 0.05, 0.05) by joint1-4, in current units of 1.9115 A,
# a 1.5 A limit, each motor's torque constant (N m / A), in joint order finger1 joint1 ... finger5 joint4.
_PEN_MIT_KP, _PEN_MIT_KD, _PEN_CURRENT_LIMIT_A, _PEN_AMPS_PER_MIT_UNIT = 3.0, (0.075, 0.07, 0.05, 0.05), 1.5, 1.9114709702965849
PEN_TORQUE_CONSTANT = (
    0.4136, 0.3545, 0.2216, 0.1329, 0.4136, 0.1673, 0.1673, 0.1673, 0.4136, 0.1673,
    0.1673, 0.1673, 0.4136, 0.1673, 0.1673, 0.1673, 0.4461, 0.1115, 0.1115, 0.1115,
)  # fmt: skip
PEN_ARMATURE = (
    1.457162e-4, 1.366389e-4, 1.273553e-4, 8.768902e-5, 1.130474e-4, 5.127161e-5, 4.843783e-5, 7.906193e-5, 2.011048e-4,
    7.106655e-5, 6.054746e-5, 5.659272e-5, 1.393897e-4, 3.544108e-5, 5.233974e-5, 6.047948e-5, 9.706259e-5, 3.826054e-5,
    4.664456e-5, 4.743778e-5,
)  # fmt: skip
PEN_DAMPING = (
    0.0026915050, 0.0042812198, 0.0014135711, 0.0005131806, 0.0010510923, 0.0, 0.0010302809, 0.0000663526, 0.0021587672,
    0.0008842859, 0.0012610488, 0.0001128493, 0.0014506542, 0.0, 0.0007149635, 0.0, 0.0, 0.0, 0.0016246495, 0.0,
)  # fmt: skip
PEN_FRICTIONLOSS = (
    0.0367355430, 0.0342266392, 0.0187921182, 0.0122545518, 0.0377084683, 0.0177932607, 0.0297927367, 0.0161822467,
    0.0355644840, 0.0240616629, 0.0127755677, 0.0109169800, 0.0528257763, 0.0266927477, 0.0148677454, 0.0215947297,
    0.0338251954, 0.0261331247, 0.0142008972, 0.0129471168,
)  # fmt: skip


def apply_hand2_identified(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """apply_hand2_identified: the identified gains and force limits on the actuators, the baseline's (looser) joint
    actuator-force limits, and per-joint damping, frictionloss and armature."""
    joints = [f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)]
    if [a.target for a in spec.actuators] != joints:
        raise ValueError("Wuji Hand 2 actuator order differs from the identified calibration's")
    for i, act in enumerate(spec.actuators):
        kt = PEN_TORQUE_CONSTANT[i]
        kp, kv = kt * _PEN_AMPS_PER_MIT_UNIT * _PEN_MIT_KP, kt * _PEN_AMPS_PER_MIT_UNIT * _PEN_MIT_KD[i % 4]
        limit = kt * _PEN_CURRENT_LIMIT_A
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kv
        act.forcerange = (-limit, limit)
        joint_limit = HAND2_REORIENT_ACTUATOR_FORCE_LIMITS[act.target]  # = the pen baseline's joint torque limits
        j = spec.joint(act.target)
        j.actfrcrange, j.actfrclimited = (-joint_limit, joint_limit), mujoco.mjtLimited.mjLIMITED_TRUE
        j.damping[0], j.frictionloss, j.armature = PEN_DAMPING[i], PEN_FRICTIONLOSS[i], PEN_ARMATURE[i]
    return spec


def hand2_pen_spec() -> mujoco.MjSpec:
    """Hand 2 for pen spin (get_hand2_pen_spin_spec + get_pen_spin_hand2_cfg): the identified actuators, the reorient
    task's capsule overlay (Wuji keeps a task-local copy of the same capsules; no jig, tag or rig), and contact
    defaults on the palm and finger collision geoms only (condim 4)."""
    spec = apply_hand2_reorient_collision_overlay(apply_hand2_identified(hand2_spec()))
    patterns = [re.compile(p) for p in PEN_HAND2_CONTACT_GEOMS]
    for g in spec.geoms:
        if any(p.search(g.name) for p in patterns):
            g.condim = PEN_HAND2_CONDIM
            g.priority, g.friction = PEN_HAND2_CONTACT["priority"], PEN_HAND2_CONTACT["friction"]
            g.solref, g.solimp = PEN_HAND2_CONTACT["solref"], PEN_HAND2_CONTACT["solimp"]
    return spec


def pen_spec(mass: float = PEN_MASS_KG) -> mujoco.MjSpec:
    """The 250 mm pen in the +X tracking frame with its inertia scaled to mass (get_tracking_pen_spec)."""
    spec = mujoco.MjSpec.from_file(str(PEN_XML))
    source = spec.compile().body("cube")
    body = spec.body("cube")
    body.explicitinertial = 1
    body.mass = mass
    body.ipos, body.iquat = source.ipos.copy(), source.iquat.copy()
    body.inertia = source.inertia.copy() * (mass / float(source.mass[0]))
    return spec
