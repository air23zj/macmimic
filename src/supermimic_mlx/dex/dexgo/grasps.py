# SPDX-License-Identifier: Apache-2.0
"""DexGO's grasp library (arXiv 2611.36195; the paper takes its pinch and enveloping grasps from UniCross, which is not
released): candidate grasps from pre-shapes on a grid along each object, kept only if they hold in physics.

Families (PRESHAPES), all for Wuji Hand 2 in its wrist (= palm) frame: fingers along -z, the thumb on the +x side, the
palm facing +y.
    pinch_across   thumb against the index and middle fingertips, the fingers curled down to a pinch ~10 cm in front of
                   the palm (the pinch axis roughly along z); the object's long axis along x, across the fingers.
    envelop_wrap   the object across the lower palm (long axis along x), the four fingers and the thumb wrapped round
                   it.
    envelop_side   the same with the thumb alongside the object instead of wrapped round it.
A pinch with the object along the fingers (pinch_along) was tried and dropped (ruling T4-a): with the object's axis
along y, along the curled fingers and held 2-6 cm from an end, and with a lateral pinch against the side of a curled
index finger (axis along y or z), 0-7 % of candidates passed on 8 training objects at impratio 10 (the curled fingers
occupy the space the object needs, most lateral candidates start in contact, and an object hanging from a fingertip
pinch near its end slips out).
All families put the object's longer part towards the little finger (measured at impratio 1: better yields than
towards the thumb for pinch_across and envelop_side, a little lower for envelop_wrap), so that a pinch and an
enveloping grasp at the same azimuth hold the object the same way round: the object-to-hand rotation between a pinch
and an enveloping grasp near the same end comes from their azimuths (the in-hand roll about the long axis, 0-180 deg),
their tilts and how each settles.

Candidates (candidates()): grasp points along the long axis every 1 cm (centred on the object's centre; enveloping not
within 2 cm of an end, pinch_across not within 1 cm), azimuths every 15 deg (the side of the object that faces the
palm), and a small seeded wrist tilt (up to 5 deg about the two axes across the approach direction, hand x and z,
about the grasp point). The object's pose in the wrist frame follows from the family: enveloping grasps put the object
against the palm (2 mm clear of the palm collision mesh, from the section's geometry at that azimuth, tilt and axial
position and then MuJoCo's distance query); pinches put the object's axis where the closing fingertips meet a section
of its width (the fingers' closing path is precomputed), offset towards the palm by half its half width so that the
fingertips meet it below its equator (seen from the palm), not above it, where the squeeze would push it out.

The check (check(), spec section 3), in worlds of a DexGoEnv built with randomize=False and the physics the library on
disk was generated with, the pyramidal cone without noslip (cone=CHECK_CONE, noslip_iterations=CHECK_NOSLIP_ITERATIONS;
the training scene has had the elliptic cone since ruling P3-e), the hand palm down at the workspace centre (gravity
pulls the object away from the palm):
    1. reset into the candidate with the fingers open; the object held in place (scene.hold_objects, a weld);
    2. close the fingers along the straight joint-space path from the open to the closed pre-shape over 0.5 s; each
       finger stops when it first touches the object, its command then a fixed share of the path past that point (the
       PD squeeze), as a grasp controller closes to contact (a family without a squeeze closes fully);
    3. hold 0.1 s and release the object: its pose in the wrist frame at the release is the reference pose; let it
       settle for 0.6 s: the stored grasp is this settled state (the object's pose in the wrist frame, the finger
       joints, the finger commands that hold it);
    4. lift the wrist 5 cm and tilt it 20 deg about two axes over 1 s (the wrist target, a mocap body, set every two
       physics steps): the tilt ramps up about world x, sweeps once round a 20 deg cone (so the tilt about world x and
       about world y each reach +-20 deg) and ramps back down; then hold 0.2 s;
    5. accept if (a) the stored grasp is within 2 cm and 20 deg of the release pose (the object may seat into the hand,
       not swing or slip away), (b) at every sample (every two physics steps) of the shake and the hold after it the
       object stayed within 1 cm and 10 deg of the stored grasp, both in the wrist frame, and (c) the contact rule holds
       at the stored grasp and at the end: pinch, the thumb's distal phalanx (tip or link 4) and at least one other
       finger's, and no palm contact; enveloping, the palm and at least three fingers (any link of a finger counts).
Ruling T4-i: enveloping grasps seat a median 12-16 deg / 12-15 mm onto the finger cage after the release and then hold,
a stable grasp at the stored pose; an end-heavy object pinched far from its centre of mass swings 57-134 deg towards
hanging and fails (a); a slow slip that continues past the settle fails (b), which takes the max deviation over the
whole 1.2 s shake-and-hold window, not its end state.

Library files: one npz per object, <dir>/<oid:03d>.npz, a directory per split; each carries its split and object
fingerprint (load_library checks them against given objects) and, per grasp, the nominal axial / azimuth and the
measured axial_meas / roll_meas (grasp_coords).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ... import nprot
from ..events import quat_mul
from . import env as E
from . import scene as sc
from .objects import ObjectParams

GRID_STEP = 0.01  # m between grasp points along the long axis
AZIMUTH_STEP = 15.0  # deg
TILT_MAX = np.deg2rad(5.0)  # per axis
PALM_GAP = 0.002  # m between an enveloped object and the palm collision mesh at the reset
PAD = 0.008  # m from a fingertip collision mesh's centre to its pad surface
PAIR_AXIAL = 0.03  # m: pinch / envelop pairs closer than this along the axis are "near the same end"

CLOSE_STEPS, HOLD_STEPS, SETTLE_STEPS, SHAKE_STEPS, POST_STEPS = 60, 12, 72, 120, 24  # physics steps of 1/120 s
CTRL_EVERY = 2  # physics steps between finger / wrist target updates
LIFT = 0.05  # m
TILT = np.deg2rad(20.0)
POS_TOL, ROT_TOL = 0.01, np.deg2rad(10.0)  # shake and hold, from the stored grasp
SETTLE_POS_TOL, SETTLE_ROT_TOL = 0.02, np.deg2rad(20.0)  # the stored grasp from the release pose (ruling T4-i)
# The check's physics: the pyramidal cone without noslip, as the library on disk was generated and rulings T4-a / T4-i
# measured; the training scene's contacts (scene.CONE, scene.NOSLIP_ITERATIONS) may differ (ruling P3-e: elliptic).
# With noslip (ruling P3-c's 5 iterations) the shake shook the light rod's enveloping grasps more (2 cm off centre: 20
# of 24 azimuths accepted, not 24; the largest shake deviation 30 deg, not 3.7).
CHECK_CONE = "pyramidal"
CHECK_NOSLIP_ITERATIONS = 0

# palm down: hand x = world x, hand y (the palm normal) = world -z, hand z (the wrist side) = world y
WRIST_QUAT = nprot.mat_to_quat(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]))
TYPES = ("pinch", "envelop")


@dataclass(frozen=True, eq=False)
class Preshape:
    """One grasp family: finger configurations (20, thumb .. little finger, joint 1-4) and where the object sits in the
    wrist frame. axis: the direction (hand frame) in which the object's longer part extends from the grasp point; ref:
    the hand-frame direction the azimuth's side of the object faces (towards the palm);
    point: the grasp point (enveloping: on the palm face, x and z used; pinches: from the closing path); end: (min, max)
    distance of the grasp point from the nearer end; squeeze: guarded closing, the share of the open-to-closed path a
    finger is commanded past its first contact (None: close fully); bias: pinches, the object's offset towards the palm
    in half widths."""

    name: str
    type: str
    open: np.ndarray
    closed: np.ndarray
    axis: np.ndarray
    ref: np.ndarray
    point: np.ndarray
    end: tuple[float, float]
    squeeze: float | None
    bias: float = 0.0


@dataclass(frozen=True, eq=False)
class Candidate:
    """A grasp to check: the object's pose in the wrist frame (position, quaternion wxyz) and the fingers' start."""

    oid: int
    family: str
    axial: float  # m, grasp point along the object's long axis from its centre
    azimuth: float  # deg
    tilt: np.ndarray  # (3,) rotation vector (hand frame) applied about the grasp point
    object_in_wrist: np.ndarray  # (7,)


@dataclass(frozen=True, eq=False)
class Grasp:
    """A checked grasp: the settled object pose in the wrist frame (C*) and finger joints (q*); finger_cmd, the finger
    position targets that held it (q* plus the PD squeeze). axial / azimuth are the candidate's nominal grid values
    (the sign of axial says which way round the object is held: end_side); axial_meas / roll_meas are measured from
    object_in_wrist (grasp_coords): the settle and the seeded tilt move the grasp along and round the object."""

    oid: int
    type: str  # "pinch" | "envelop"
    family: str
    axial: float
    azimuth: float
    object_in_wrist: np.ndarray  # (7,)
    finger_q: np.ndarray  # (20,)
    finger_cmd: np.ndarray | None = None  # (20,)
    axial_meas: float | None = None  # m
    roll_meas: float | None = None  # deg, in [0, 360)


def _q(thumb, index, middle, ring, little) -> np.ndarray:
    return np.array([*thumb, *index, *middle, *ring, *little], np.float64)


_FLAT = (0.0, 0.0, 0.1, 0.1)
_PINCH_OPEN = _q((0.51, -1.48, 1.13, 0.93), (0.74, -0.07, 0.51, 0.25), (0.81, 0.02, 0.51, 0.25), _FLAT, _FLAT)
_PINCH_CLOSED = _q((1.15, -0.58, 0.09, 0.02), (1.51, -0.25, -0.02, -0.06), (1.57, 0.02, -0.02, -0.07), _FLAT, _FLAT)
_ENVELOP_OPEN = _q((-0.5, -0.8, 0.0, 0.0), _FLAT, _FLAT, _FLAT, _FLAT)
_FIST = (1.4, 0.0, 1.6, 1.2)
_X, _Y, _ = np.eye(3)
PRESHAPES: dict[str, Preshape] = {
    "pinch_across": Preshape("pinch_across", "pinch", _PINCH_OPEN, _PINCH_CLOSED, -_X, -_Y, np.zeros(3), (0.01, np.inf),
                             squeeze=0.25, bias=0.5),
    "envelop_wrap": Preshape("envelop_wrap", "envelop", _ENVELOP_OPEN, _q((1.0, 0.2, 1.0, 0.8), *[_FIST] * 4), -_X, -_Y,
                             np.array([0.0, 0.0, -0.055]), (0.02, np.inf), squeeze=0.4),
    "envelop_side": Preshape("envelop_side", "envelop", _ENVELOP_OPEN, _q((0.2, 0.3, 0.6, 0.4), *[_FIST] * 4), -_X, -_Y,
                             np.array([0.0, 0.0, -0.055]), (0.02, np.inf), squeeze=0.4),
}  # fmt: skip


# ------------------------------------------------------------------ hand geometry (wrist frame)
@functools.cache
def _hand() -> tuple[mujoco.MjModel, np.ndarray, list[int]]:
    """The hand alone (palm at the origin), its finger qpos addresses and the five fingertip collision geoms."""
    m = sc._hand_spec().compile()
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in sc.FINGER_JOINTS])
    tips = [m.geom(f"right_finger{f}_tip_sensor_col").id for f in range(1, 6)]
    return m, qadr, tips


@functools.cache
def _palm_face() -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """The palm collision mesh's front face (its bounding box's +x face, towards the fingers' flexion side): unit
    normal n, offset (n . p = offset on the face), centre, in-face axes (2, 3) and their half extents (2,)."""
    m, _, _ = _hand()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = m.geom("right_palm_collision").id
    R, c, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g].copy(), m.geom_size[g]
    n = R[:, 0] * np.sign(R[1, 0])  # the face towards +y
    return n, float(n @ c + h[0]), c, R[:, 1:].T.copy(), h[1:].copy()


@functools.cache
def _closing_path(family: str, n: int = 201) -> tuple[np.ndarray, np.ndarray]:
    """Thumb tip and index / middle tip midpoint (n, 3 each, wrist frame) along a pinch family's open-to-closed path."""
    pre = PRESHAPES[family]
    m, qadr, tips = _hand()
    d = mujoco.MjData(m)
    thumb, fingers = np.zeros((n, 3)), np.zeros((n, 3))
    for i, s in enumerate(np.linspace(0.0, 1.0, n)):
        d.qpos[qadr] = pre.open + s * (pre.closed - pre.open)
        mujoco.mj_kinematics(m, d)
        thumb[i] = d.geom_xpos[tips[0]]
        fingers[i] = 0.5 * (d.geom_xpos[tips[1]] + d.geom_xpos[tips[2]])
    return thumb, fingers


# ------------------------------------------------------------------ object geometry
def _scale(p: ObjectParams, z: np.ndarray) -> np.ndarray:
    """Section scale at axial positions z (objects._scales, continuous)."""
    t = np.clip((np.asarray(z) + 0.5 * p.length) / p.length, 0.0, 1.0)
    if p.bulge != 1.0:
        return 1.0 + (p.bulge - 1.0) * np.sin(np.pi * t)
    return 1.0 + (p.taper - 1.0) * t


def _ring(p: ObjectParams, k_round: int = 32) -> np.ndarray:
    """Unit-scale section outline (k, 2): exact vertices for square and hexagon, a k_round-gon for round."""
    if p.section == "round":
        a = 2 * np.pi * np.arange(k_round) / k_round
        return 0.5 * p.width * np.stack([np.cos(a), np.sin(a)], 1)
    if p.section == "square":
        hx, hy = 0.5 * p.width, 0.5 * p.thickness
        return np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    a = np.pi / 6 + np.pi / 3 * np.arange(6)
    return (p.width / np.sqrt(3.0)) * np.stack([np.cos(a), np.sin(a)], 1)


def _support(p: ObjectParams, z: float, u: np.ndarray) -> float:
    """The section's extent from the axis in the (object-frame, in-section) direction u at axial position z."""
    u = np.asarray(u, np.float64)[:2]
    u = u / max(np.linalg.norm(u), 1e-9)
    if p.section == "round":
        return float(0.5 * p.width * _scale(p, z))
    return float((_ring(p) @ u).max() * _scale(p, z))


def _points(p: ObjectParams, z0: float, half: float, dz: float = 0.005) -> np.ndarray:
    """Surface points (k, 3) of the object between axial positions z0 - half and z0 + half (clipped to the object)."""
    zs = np.arange(max(z0 - half, -0.5 * p.length), min(z0 + half, 0.5 * p.length) + 1e-9, dz)
    ring = _ring(p)
    return np.concatenate([np.column_stack([ring * _scale(p, z), np.full(len(ring), z)]) for z in zs])


# ------------------------------------------------------------------ candidates
def _axial_grid(p: ObjectParams, end: tuple[float, float]) -> np.ndarray:
    """Grasp points every GRID_STEP from the centre whose distance from the nearer end lies in end = (min, max)."""
    k = np.arange(-int(0.5 * p.length / GRID_STEP) - 1, int(0.5 * p.length / GRID_STEP) + 2)
    z = np.round(k * GRID_STEP, 6)
    to_end = 0.5 * p.length - np.abs(z)
    return z[(to_end >= end[0] - 1e-9) & (to_end <= end[1] + 1e-9)]


def _rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def object_rotation(pre: Preshape, axial: float, azimuth: float, tilt: np.ndarray) -> np.ndarray:
    """The object's orientation in the wrist frame (3, 3): its long axis along -sign(axial) * pre.axis (so its longer
    part extends along pre.axis), its azimuth direction facing pre.ref, then the tilt (hand frame)."""
    ez = -(1.0 if axial >= 0 else -1.0) * pre.axis
    ex = pre.ref
    R = np.stack([ex, np.cross(ez, ex), ez], 1) @ _rotz(-np.deg2rad(azimuth))
    return nprot.so3_exp(np.asarray(tilt, np.float64)) @ R


@functools.lru_cache(maxsize=4)
def _palm_probe(p: ObjectParams) -> tuple[mujoco.MjModel, mujoco.MjData, sc.SceneIndex, int]:
    """A scene of object p alone, the wrist at the origin (its world frame is the wrist frame), for palm distances."""
    m, ix = sc.build_model([p])
    d = mujoco.MjData(m)
    d.qpos[ix.wrist_qpos] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    return m, d, ix, m.geom("right_palm_collision").id


def _palm_distance(p: ObjectParams, pos: np.ndarray, R: np.ndarray) -> float:
    """Distance (m, < 0 in penetration, capped at 0.05) from the palm collision mesh to object p at pos, R (wrist
    frame)."""
    m, d, ix, g = _palm_probe(p)
    d.qpos[ix.object_qpos] = np.concatenate([pos, nprot.mat_to_quat(R)])
    mujoco.mj_kinematics(m, d)
    return float(mujoco.mj_geomDistance(m, d, g, ix.object_geom, 0.05, None))


def _envelop_pose(pre: Preshape, p: ObjectParams, axial: float, R: np.ndarray) -> np.ndarray:
    """Object position (wrist frame) for an enveloping grasp: the grasp point on the palm mesh's bounding-box face at
    pre.point's x, z; the object's nearest surface point over the palm PALM_GAP clear of that face (from the section's
    geometry); then along the face normal until it is PALM_GAP clear of the palm mesh itself (two distance queries)."""
    n, off, c, axes, half = _palm_face()
    g = pre.point.copy()
    g[1] = (off - n[0] * g[0] - n[2] * g[2]) / n[1]  # onto the face plane
    t = g - R @ np.array([0.0, 0.0, axial])
    pts = _points(p, axial, 0.06) @ R.T + t
    rel = pts - c
    inside = np.all(np.abs(rel @ axes.T) <= half, axis=1)
    dist = pts[inside] @ n - off if inside.any() else pts @ n - off
    t = t + (PALM_GAP - dist.min()) * n
    for _ in range(2):
        t = t + (PALM_GAP - _palm_distance(p, t, R)) * n
    return t


def _pinch_pose(pre: Preshape, p: ObjectParams, axial: float, R: np.ndarray) -> np.ndarray:
    """Object position (wrist frame) for a pinch: the axis point at the grasp where the closing thumb and finger tips
    are a section's width (+ pads) apart, moved towards the palm by bias half widths."""
    thumb, fingers = _closing_path(pre.name)
    gap = np.linalg.norm(fingers - thumb, axis=-1)
    k = len(gap) // 2
    for _ in range(3):  # the section's width along the pinch direction at the contact, and that contact
        d = (fingers[k] - thumb[k]) / max(gap[k], 1e-9)
        w = 2.0 * _support(p, axial, R.T @ d)
        k = int(np.argmax(gap <= w + 2 * PAD)) if np.any(gap <= w + 2 * PAD) else len(gap) - 1
    d = (fingers[k] - thumb[k]) / max(gap[k], 1e-9)
    up = -_Y + d[1] * d  # towards the palm, across the pinch direction
    centre = 0.5 * (thumb[k] + fingers[k]) + pre.bias * 0.5 * w * up / max(np.linalg.norm(up), 1e-9)
    return centre - R @ np.array([0.0, 0.0, axial])


def candidates(p: ObjectParams, family: str, seed: int = 0) -> list[Candidate]:
    """The family's candidates for object p: grasp points along the axis (1 cm steps within the family's end range),
    azimuths every 15 deg, each with a seeded tilt (uniform, up to 5 deg about hand x and z)."""
    pre = PRESHAPES[family]
    rng = np.random.default_rng([seed, p.oid, 0 if p.split == "train" else 1, list(PRESHAPES).index(family)])
    out = []
    for axial in _axial_grid(p, pre.end):
        for azimuth in np.arange(0.0, 360.0, AZIMUTH_STEP):
            tilt = np.array([rng.uniform(-TILT_MAX, TILT_MAX), 0.0, rng.uniform(-TILT_MAX, TILT_MAX)])
            R = object_rotation(pre, float(axial), float(azimuth), tilt)
            pos = (_envelop_pose if pre.type == "envelop" else _pinch_pose)(pre, p, float(axial), R)
            out.append(Candidate(p.oid, family, float(axial), float(azimuth), tilt,
                                 np.concatenate([pos, nprot.mat_to_quat(R)])))  # fmt: skip
    return out


# ------------------------------------------------------------------ the check
_NAMES = list(sc.SENSOR_BODIES)
_DISTAL = [[_NAMES.index(f"tip{f}"), _NAMES.index(f"link{f}_4")] for f in range(1, 6)]
_FINGER = [[_NAMES.index(f"tip{f}")] + [_NAMES.index(f"link{f}_{j}") for j in range(1, 5)] for f in range(1, 6)]
_PALM = _NAMES.index("palm")


def contact_rule(kind: str, contact: np.ndarray) -> np.ndarray:
    """(N,) bool: the type's contact rule on (N, 26) contact flags (pinch: thumb distal phalanx, another finger's, no
    palm; envelop: palm and >= 3 fingers)."""
    c = np.asarray(contact, bool)
    if kind == "pinch":
        distal = np.stack([c[:, i].any(-1) for i in _DISTAL], -1)
        return distal[:, 0] & distal[:, 1:].any(-1) & ~c[:, _PALM]
    fingers = np.stack([c[:, i].any(-1) for i in _FINGER], -1).sum(-1)
    return c[:, _PALM] & (fingers >= 3)


def shake_tilt(t: float) -> np.ndarray:
    """Tilt (rotation vector about world x, y, 0; rad) at shake time t in [0, 1]: a cosine ramp up about x over 0.2 s,
    one turn round the 20 deg cone over 0.6 s, a ramp back down over 0.2 s."""
    if t < 0.2:
        r, a = 0.5 * (1.0 - np.cos(np.pi * t / 0.2)), 0.0
    elif t < 0.8:
        r, a = 1.0, 2.0 * np.pi * (t - 0.2) / 0.6
    else:
        r, a = 0.5 * (1.0 + np.cos(np.pi * min(t - 0.8, 0.2) / 0.2)), 0.0
    return TILT * r * np.array([np.cos(a), np.sin(a), 0.0])


def _qconj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _in_wrist(env: E.DexGoEnv) -> tuple[np.ndarray, np.ndarray]:
    """Every world's object pose in its measured wrist frame: position (N, 3), quaternion (N, 4)."""
    s = env.state()
    R = nprot.quat_to_mat(s["wrist_quat"])
    pos = np.einsum("nji,nj->ni", R, s["object_pos"] - s["wrist_pos"])
    return pos, quat_mul(_qconj(s["wrist_quat"]), s["object_quat"])


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * np.arccos(np.clip(np.abs(np.sum(a * b, -1)), 0.0, 1.0))


def _object_index(env: E.DexGoEnv, p: ObjectParams) -> int:
    for i, o in enumerate(env.objects):
        if (o.split, o.oid) == (p.split, p.oid):
            return i
    raise ValueError(f"object ({p.split}, {p.oid}) is not one of the env's objects")


def run_check(env: E.DexGoEnv, p: ObjectParams, cands: list[Candidate]) -> dict[str, np.ndarray]:
    """The check of every candidate (in chunks of env.N worlds). Returns per candidate: accepted; settle_disp (m) /
    settle_rot (rad), the stored (settled) grasp's deviation from the object's pose at the release; shake_disp /
    shake_rot, the largest deviation from the stored grasp over the shake and the hold after it; max_disp / max_rot
    (diagnostic), the largest deviation from the release pose over the settle, shake and hold; rule_grasp / rule_end
    (the contact rule at the stored grasp and at the end); and the stored grasp: object_in_wrist (7), finger_q (20),
    finger_cmd (20). Poses are the object's in the wrist frame."""
    if env.randomize:
        raise ValueError("the grasp check needs a DexGoEnv with randomize=False")
    cone = getattr(mujoco.mjtCone, f"mjCONE_{CHECK_CONE.upper()}")
    if env.model.opt.noslip_iterations != CHECK_NOSLIP_ITERATIONS or int(env.model.opt.cone) != int(cone):
        raise ValueError(f"the grasp check needs a DexGoEnv with the library's physics: cone={CHECK_CONE!r}, "
                         f"noslip_iterations={CHECK_NOSLIP_ITERATIONS} (CHECK_CONE, CHECK_NOSLIP_ITERATIONS)")  # fmt: skip
    oi, n = _object_index(env, p), len(cands)
    out = {k: np.zeros(n) for k in ("max_disp", "max_rot", "settle_disp", "settle_rot", "shake_disp", "shake_rot")}
    out.update(
        accepted=np.zeros(n, bool),
        rule_grasp=np.zeros(n, bool),
        rule_end=np.zeros(n, bool),
        object_in_wrist=np.zeros((n, 7)),
        finger_q=np.zeros((n, E.NF)),
        finger_cmd=np.zeros((n, E.NF)),
    )
    for lo in range(0, n, env.N):
        chunk = cands[lo : lo + env.N]
        res = _check_chunk(env, oi, chunk)
        for k, v in res.items():
            out[k][lo : lo + len(chunk)] = v[: len(chunk)]
    return out


def _check_chunk(env: E.DexGoEnv, oi: int, chunk: list[Candidate]) -> dict[str, np.ndarray]:
    N, k = env.N, len(chunk)
    rows = list(chunk) + [chunk[-1]] * (N - k)  # spare worlds repeat the last candidate
    pres = [PRESHAPES[c.family] for c in rows]
    ids = np.arange(N)
    q_open = np.stack([pr.open for pr in pres])
    q_closed = np.stack([pr.closed for pr in pres])
    squeeze = np.array([np.nan if pr.squeeze is None else pr.squeeze for pr in pres])
    kinds = np.array([pr.type for pr in pres])
    centre = np.array(sc.WORKSPACE_CENTRE)
    env.reset(ids, np.full(N, oi), np.broadcast_to(centre, (N, 3)), np.broadcast_to(WRIST_QUAT, (N, 4)), q_open,
              np.stack([c.object_in_wrist for c in rows]))  # fmt: skip
    sc.hold_objects(env.batch, env.index, ids)
    act, mocap = env.index.finger_act, env.index.mocap_id

    def command(cmd):
        env.cmd[:] = cmd
        env.ctrl[:, act] = cmd

    # close: each finger along its straight path; guarded families stop a fixed share past the first contact
    s = np.zeros((N, 5))
    stopped = np.zeros((N, 5), bool)
    guarded = ~np.isnan(squeeze)
    rate = CTRL_EVERY / CLOSE_STEPS
    for _ in range(CLOSE_STEPS // CTRL_EVERY):
        touch = np.stack([env.state()["contact"][:, i].any(-1) for i in _FINGER], -1) & guarded[:, None]
        new = touch & ~stopped
        s[new] = np.minimum(s[new] + np.repeat(squeeze[:, None], 5, 1)[new], 1.0)
        stopped |= touch
        s[~stopped] = np.minimum(s[~stopped] + rate, 1.0)
        command(q_open + (q_closed - q_open) * np.repeat(s, 4, axis=1))
        env.batch.step(nstep=CTRL_EVERY)
    env.batch.step(nstep=HOLD_STEPS)
    # the reference: the object's pose in the wrist frame at the release; every later sample is measured against it
    pos_r, quat_r = _in_wrist(env)
    max_disp, max_rot = np.zeros(N), np.zeros(N)

    def track():
        pos, quat = _in_wrist(env)
        disp, rot = np.linalg.norm(pos - pos_r, axis=-1), _angle(quat, quat_r)
        np.maximum(max_disp, disp, out=max_disp)
        np.maximum(max_rot, rot, out=max_rot)
        return pos, quat, disp, rot

    sc.hold_objects(env.batch, env.index, ids, active=False)
    for _ in range(SETTLE_STEPS // CTRL_EVERY):
        env.batch.step(nstep=CTRL_EVERY)
        pos0, quat0, settle_disp, settle_rot = track()

    st = env.state()
    grasp_rule = _rules(kinds, st["contact"])
    result = {"object_in_wrist": np.concatenate([pos0, quat0], -1), "finger_q": st["finger_q"],
              "finger_cmd": env.cmd.copy(), "rule_grasp": grasp_rule, "settle_disp": settle_disp,
              "settle_rot": settle_rot}  # fmt: skip
    shake_disp, shake_rot = np.zeros(N), np.zeros(N)
    for i in range((SHAKE_STEPS + POST_STEPS) // CTRL_EVERY):
        t = min(1.0, (i + 0.5) * CTRL_EVERY / SHAKE_STEPS)
        env.mocap_pos[:, mocap] = centre + [0.0, 0.0, LIFT * 0.5 * (1.0 - np.cos(np.pi * t))]
        env.mocap_quat[:, mocap] = quat_mul(E.rotvec_quat(shake_tilt(t)), WRIST_QUAT)
        env.batch.step(nstep=CTRL_EVERY)
        pos, quat, _, _ = track()
        np.maximum(shake_disp, np.linalg.norm(pos - pos0, axis=-1), out=shake_disp)
        np.maximum(shake_rot, _angle(quat, quat0), out=shake_rot)
    end_rule = _rules(kinds, env.state()["contact"])
    result.update(max_disp=max_disp, max_rot=max_rot, shake_disp=shake_disp, shake_rot=shake_rot, rule_end=end_rule,
                  accepted=(settle_disp <= SETTLE_POS_TOL) & (settle_rot <= SETTLE_ROT_TOL) & (shake_disp <= POS_TOL)
                  & (shake_rot <= ROT_TOL) & grasp_rule & end_rule)  # fmt: skip
    return result


def _rules(kinds: np.ndarray, contact: np.ndarray) -> np.ndarray:
    out = np.zeros(len(kinds), bool)
    for kind in TYPES:
        sel = kinds == kind
        if sel.any():
            out[sel] = contact_rule(kind, contact[sel])
    return out


def grasps_from(cands: list[Candidate], result: dict[str, np.ndarray]) -> list[Grasp]:
    """The accepted candidates of a run_check result as grasps (their settled state before the shake), with their
    measured coordinates."""
    out = []
    for i, c in enumerate(cands):
        if result["accepted"][i]:
            oiw = result["object_in_wrist"][i].copy()
            axial, roll = grasp_coords(c.family, oiw)
            out.append(Grasp(c.oid, PRESHAPES[c.family].type, c.family, c.axial, c.azimuth, oiw,
                             result["finger_q"][i].copy(), result["finger_cmd"][i].copy(), axial, roll))  # fmt: skip
    return out


def check(env: E.DexGoEnv, p: ObjectParams, cands: list[Candidate]) -> list[Grasp]:
    """The accepted candidates as grasps (their settled state before the shake)."""
    return grasps_from(cands, run_check(env, p, cands))


# ------------------------------------------------------------------ measured grasp coordinates
@functools.cache
def _reference_point(family: str) -> np.ndarray:
    """The family's grasp point in the wrist frame: enveloping, pre.point on the palm mesh's bounding-box face;
    pinches, the thumb / finger midpoint halfway along the closing path."""
    pre = PRESHAPES[family]
    if pre.type == "envelop":
        n, off, _, _, _ = _palm_face()
        g = pre.point.copy()
        g[1] = (off - n[0] * g[0] - n[2] * g[2]) / n[1]
        return g
    thumb, fingers = _closing_path(family)
    k = len(thumb) // 2
    return 0.5 * (thumb[k] + fingers[k])


def grasp_coords(family: str, object_in_wrist: np.ndarray) -> tuple[float, float]:
    """(axial m, roll deg in [0, 360)) of a grasp, measured from its object pose in the wrist frame: axial, where the
    object's long axis crosses the plane through the family's grasp point across the family's axis (hand x), in the
    object's frame; roll, the azimuth of the side of the object facing the family's ref direction (the palm), as
    candidates() defines the azimuth. A candidate with no tilt measures its own axial (to the mm the placement moves
    the axis point off that plane) and azimuth."""
    pre = PRESHAPES[family]
    oiw = np.asarray(object_in_wrist, np.float64)
    R = nprot.quat_to_mat(oiw[3:] / np.linalg.norm(oiw[3:]))
    t, ez = oiw[:3], R[:, 2]
    a = pre.axis / np.linalg.norm(pre.axis)
    axial = float((_reference_point(family) - t) @ a / (ez @ a))
    u = R.T @ pre.ref
    roll = float(np.degrees(np.arctan2(u[1], u[0])) % 360.0)
    return axial, roll


def object_fingerprint(p: ObjectParams) -> str:
    """A short hash of every ObjectParams field: library files carry it so a grasp is never paired with the wrong
    object (train and test oids overlap)."""
    return hashlib.sha256(json.dumps(dataclasses.asdict(p), sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ library
def _measured(g: Grasp) -> tuple[float, float]:
    return (g.axial_meas, g.roll_meas) if g.axial_meas is not None else grasp_coords(g.family, g.object_in_wrist)


def save_library(path: str | Path, grasps: list[Grasp], objects: list[ObjectParams]) -> None:
    """Write grasps of one split as exactly the library in <path>: one npz per object (<path>/<oid:03d>.npz) with its
    split and object fingerprint, the nominal axial / azimuth and the measured axial_meas / roll_meas; object files
    already there are removed first, so the directory never mixes in objects from an earlier run. objects: the split's
    objects (every grasp's oid among them)."""
    splits = {o.split for o in objects}
    if len(splits) != 1:
        raise ValueError(f"save_library takes the objects of one split, got splits {sorted(splits)}")
    by_obj = {o.oid: o for o in objects}
    missing = sorted({g.oid for g in grasps} - set(by_obj))
    if missing:
        raise ValueError(f"grasps of oids {missing} have no object among the given ones")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for f in path.glob("[0-9][0-9][0-9].npz"):
        f.unlink()
    by_oid: dict[int, list[Grasp]] = {}
    for g in grasps:
        by_oid.setdefault(g.oid, []).append(g)
    for oid, gs in by_oid.items():
        cmd = [g.finger_cmd if g.finger_cmd is not None else np.full(20, np.nan) for g in gs]
        meas = np.array([_measured(g) for g in gs])
        np.savez(path / f"{oid:03d}.npz", split=np.array(by_obj[oid].split), oid=np.array(oid),
                 fingerprint=np.array(object_fingerprint(by_obj[oid])),
                 type=np.array([g.type for g in gs]), family=np.array([g.family for g in gs]),
                 axial=np.array([g.axial for g in gs]), azimuth=np.array([g.azimuth for g in gs]),
                 axial_meas=meas[:, 0], roll_meas=meas[:, 1],
                 object_in_wrist=np.stack([g.object_in_wrist for g in gs]),
                 finger_q=np.stack([g.finger_q for g in gs]), finger_cmd=np.stack(cmd))  # fmt: skip


def load_library(path: str | Path, objects: list[ObjectParams] | None = None) -> dict[int, list[Grasp]]:
    """{oid: grasps} from a directory written by save_library. With objects, every file's split and object
    fingerprint must match the object of that (split, oid) among them, or ValueError (a train file against test
    objects, an object whose parameters changed, a file without identity). Files without measured coordinates get
    them computed (grasp_coords)."""
    by_key = {(o.split, o.oid): o for o in (objects or [])}
    out = {}
    for f in sorted(Path(path).glob("[0-9][0-9][0-9].npz")):
        with np.load(f) as npz:  # each array read once: indexing the lazy NpzFile per grasp re-reads it every time
            z = {k: npz[k] for k in npz.files}
        oid = int(f.stem)
        if objects is not None:
            if "split" not in z or "fingerprint" not in z:
                raise ValueError(f"{f}: no split / object fingerprint to check against the given objects")
            key = (str(z["split"]), oid)
            if key not in by_key:
                raise ValueError(f"{f}: object {key} is not among the given objects")
            if str(z["fingerprint"]) != object_fingerprint(by_key[key]):
                raise ValueError(f"{f}: object {key} differs from the one the library was generated for")
        n = len(z["axial"])
        cmd = z["finger_cmd"] if "finger_cmd" in z else np.full((n, 20), np.nan)
        stored = "axial_meas" in z
        gs = []
        for i in range(n):
            fam, oiw = str(z["family"][i]), z["object_in_wrist"][i].copy()
            meas = (float(z["axial_meas"][i]), float(z["roll_meas"][i])) if stored else grasp_coords(fam, oiw)
            c = None if np.isnan(cmd[i]).all() else cmd[i].copy()
            gs.append(Grasp(oid, str(z["type"][i]), fam, float(z["axial"][i]), float(z["azimuth"][i]), oiw,
                            z["finger_q"][i].copy(), c, *meas))  # fmt: skip
        out[oid] = gs
    return out


def end_side(axial: float | np.ndarray) -> np.ndarray:
    """The object end a grasp point is nearer to: +1 for axial >= 0 (the +z end, as object_rotation decides which way
    round the object is held), -1 below."""
    return np.where(np.asarray(axial) >= 0.0, 1, -1)


FINGERS = ("thumb", "index", "middle", "ring", "little")
ROLL_BINS = ((0.0, 15.0), (15.0, 45.0), (45.0, 90.0), (90.0, 180.0))  # |roll difference|, deg


def _coords(g: Grasp) -> tuple[float, float]:
    """Measured (axial, roll) where stored, else the nominal grid values."""
    return (g.axial_meas, g.roll_meas) if g.axial_meas is not None else (g.axial, g.azimuth)


def _pairs(library: dict[int, list[Grasp]], max_axial: float, same_end: bool) -> dict:
    rot, fin, per_finger, droll, nearest = [], [], [], [], []
    for gs in library.values():
        P = [g for g in gs if g.type == "pinch"]
        V = [g for g in gs if g.type == "envelop"]
        if not P or not V:
            continue
        cp, cv = np.array([_coords(g) for g in P]), np.array([_coords(g) for g in V])
        near = np.abs(cp[:, None, 0] - cv[None, :, 0]) <= max_axial + 1e-9
        if same_end:
            near &= end_side([g.axial for g in P])[:, None] == end_side([g.axial for g in V])[None, :]
        if not near.any():
            continue
        qp, qv = np.stack([g.object_in_wrist[3:] for g in P]), np.stack([g.object_in_wrist[3:] for g in V])
        qp, qv = qp / np.linalg.norm(qp, axis=1, keepdims=True), qv / np.linalg.norm(qv, axis=1, keepdims=True)
        r = np.degrees(2.0 * np.arccos(np.clip(np.abs(qp @ qv.T), 0.0, 1.0)))
        fp, fv = np.stack([g.finger_q for g in P]), np.stack([g.finger_q for g in V])
        d = np.degrees(np.abs(fp[:, None, :] - fv[None, :, :]))  # (P, V, 20)
        dr = np.abs((cp[:, None, 1] - cv[None, :, 1] + 180.0) % 360.0 - 180.0)
        rot.append(r[near])
        fin.append(d.mean(-1)[near])
        per_finger.append(d.reshape(*d.shape[:2], 5, 4).mean(-1)[near])
        droll.append(dr[near])
        nearest.append(np.where(near, r, np.inf).min(1)[near.any(1)])
    if not rot:
        return {"pairs": 0}
    rot, fin, droll, nearest = map(np.concatenate, (rot, fin, droll, nearest))
    per_finger = np.concatenate(per_finger)
    by_roll = {}
    for lo, hi in ROLL_BINS:
        sel = (droll >= lo) & ((droll < hi) if hi < 180.0 else (droll <= hi))
        mean = float(rot[sel].mean()) if sel.any() else None
        by_roll[f"{lo:.0f}-{hi:.0f}"] = {"pairs": int(sel.sum()), "rotation_mean": mean}
    return {"pairs": int(len(rot)), "rotation_mean": float(rot.mean()), "rotation_max": float(rot.max()),
            "finger_mean": float(fin.mean()), "finger_max": float(fin.max()),
            "rotation_nearest_mean": float(nearest.mean()),
            "finger_mean_per_finger": dict(zip(FINGERS, per_finger.mean(0).tolist())),
            "rotation_by_roll_difference": by_roll}  # fmt: skip


def pair_stats(library: dict[int, list[Grasp]], max_axial: float = PAIR_AXIAL) -> dict:
    """Grasp-type-change difficulty over the (pinch, envelop) pairs of each object near the same end: grasp points
    (measured axial, grasp_coords; the nominal value where none is stored) at most max_axial apart and on the same side
    of the object's centre (end_side of the nominal axial), so both hold the object the same way round. Object-to-hand
    rotation (deg, the angle between their object_in_wrist orientations) and finger change (deg, the mean |difference|
    over the 20 finger joints), mean and max over the pairs; rotation_nearest_mean: the mean over pinch grasps of the
    smallest rotation to any partner (the easiest change from each pinch); finger_mean_per_finger: the mean change of
    each finger's four joints; rotation_by_roll_difference: pair count and mean rotation binned by the |difference| of
    the two grasps' rolls about the long axis (both families hold the long axis along hand x, so the rotation of a pair
    is mostly that roll difference). "any_end": the same statistics without the same-end condition (pairs straddling
    the centre are held end-reversed, ~180 deg apart)."""
    return {**_pairs(library, max_axial, True), "any_end": _pairs(library, max_axial, False)}
