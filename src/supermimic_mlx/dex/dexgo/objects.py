# SPDX-License-Identifier: Apache-2.0
"""Seeded generator of DexGO's elongated objects (arXiv 2611.36195, implemented from the paper's description).

Every object has its long axis along the local z axis and its geometric centre at the origin. Sections are round,
square or regular hexagonal; a third of the objects taper (end radius ratio U(0.6, 0.9): the +z end is the small one)
and a sixth bulge (centre scale U(1.1, 1.3), ends at scale 1); the rest are plain. Plain round and square objects use
MuJoCo primitives (cylinder, box); every other shape is a lofted convex mesh of 16 rings. The centre of mass lies on the
axis at `com_frac` of the length, not at the geometric centre.

Conventions: for a round section `width` is the diameter and `thickness == width`; a square section has
`thickness == width`; a hexagonal section has `width` = flat-to-flat distance (flats at x = +-width/2) and
`thickness` set equal to `width` (unused).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

N_RINGS = 16
ROUND_SIDES = 24
LENGTH_RANGE = (0.10, 0.32)
SHORT_RANGE = (0.03, 0.05)
TAPER_RANGE = (0.6, 0.9)
BULGE_RANGE = (1.1, 1.3)
MASS_RANGE = (0.15, 0.30)
FRICTION_RANGE = (0.5, 1.0)
COM_RANGE = (0.25, 0.75)
SECTIONS = ("round", "square", "hex")
TAPER_SHARE = 1 / 3  # fraction of objects that taper
BULGE_SHARE = 1 / 6  # fraction that bulge (exclusive with taper)


@dataclass(frozen=True)
class ObjectParams:
    """One object: shape (section, length, width, thickness, taper, bulge) and physics (mass, friction, com_frac)."""

    oid: int
    split: str
    section: str
    length: float
    width: float
    thickness: float
    taper: float  # end radius ratio, 1.0 = none
    bulge: float  # centre scale, 1.0 = none
    mass: float
    friction: float
    com_frac: float


def generate(n: int, seed: int, split: str) -> list[ObjectParams]:
    """`n` objects drawn from `seed`; oid is the index in the list (the split tells train from test)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        section = SECTIONS[int(rng.integers(3))]
        length = rng.uniform(*LENGTH_RANGE)
        width = rng.uniform(*SHORT_RANGE)
        thickness = width  # every section has equal short axes (see module docstring)
        u = rng.random()
        taper = rng.uniform(*TAPER_RANGE)
        bulge = rng.uniform(*BULGE_RANGE)
        if u < TAPER_SHARE:
            bulge = 1.0
        elif u < TAPER_SHARE + BULGE_SHARE:
            taper = 1.0
        else:
            taper = bulge = 1.0
        out.append(
            ObjectParams(
                oid=i,
                split=split,
                section=section,
                length=float(length),
                width=float(width),
                thickness=float(thickness),
                taper=float(taper),
                bulge=float(bulge),
                mass=float(rng.uniform(*MASS_RANGE)),
                friction=float(rng.uniform(*FRICTION_RANGE)),
                com_frac=float(rng.uniform(*COM_RANGE)),
            )
        )
    return out


def train_objects() -> list[ObjectParams]:
    """The 123 training objects (seed 0)."""
    return generate(123, 0, "train")


def test_objects() -> list[ObjectParams]:
    """The 46 test objects (seed 1)."""
    return generate(46, 1, "test")


def _is_plain(p: ObjectParams) -> bool:
    return p.taper == 1.0 and p.bulge == 1.0


def _section_ring(p: ObjectParams) -> np.ndarray:
    """(k, 2) unit-scale section polygon, counter-clockwise."""
    if p.section == "round":
        a = 2 * np.pi * np.arange(ROUND_SIDES) / ROUND_SIDES
        return 0.5 * p.width * np.stack([np.cos(a), np.sin(a)], 1)
    if p.section == "square":
        hx, hy = 0.5 * p.width, 0.5 * p.thickness
        return np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    a = np.pi / 6 + np.pi / 3 * np.arange(6)  # vertex at 30 deg: flat at x = +-width/2
    return (p.width / np.sqrt(3.0)) * np.stack([np.cos(a), np.sin(a)], 1)


def _scales(p: ObjectParams) -> np.ndarray:
    """Section scale at each ring (concave in z, so the loft is convex)."""
    t = np.linspace(0.0, 1.0, N_RINGS)
    if p.bulge != 1.0:
        return 1.0 + (p.bulge - 1.0) * np.sin(np.pi * t)
    return 1.0 + (p.taper - 1.0) * t


def _loft(p: ObjectParams) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (R*k, 3) ring by ring from -z to +z, and the triangles (side quads, then both end caps)."""
    ring = _section_ring(p)
    k = len(ring)
    zs = np.linspace(-0.5 * p.length, 0.5 * p.length, N_RINGS)
    verts = np.concatenate([np.column_stack([ring * s, np.full(k, z)]) for s, z in zip(_scales(p), zs)])
    tris = []
    for r in range(N_RINGS - 1):
        for j in range(k):
            a, b = r * k + j, r * k + (j + 1) % k
            c, d = a + k, b + k
            tris += [(a, b, d), (a, d, c)]
    for j in range(1, k - 1):
        tris.append((0, j + 1, j))  # bottom cap, outward -z
        top = (N_RINGS - 1) * k
        tris.append((top, top + j, top + j + 1))
    return verts, np.array(tris)


def mesh_vertices(p: ObjectParams) -> np.ndarray | None:
    """Convex mesh vertices (V, 3) in the object frame; None for plain round / square (primitives)."""
    if _is_plain(p) and p.section != "hex":
        return None
    return _loft(p)[0]


def primitive(p: ObjectParams) -> tuple[int, np.ndarray] | None:
    """(mjtGeom value, MuJoCo size) for plain round (cylinder [r, half-length]) and square (box); else None."""
    if not _is_plain(p):
        return None
    if p.section == "round":
        return int(mujoco.mjtGeom.mjGEOM_CYLINDER), np.array([0.5 * p.width, 0.5 * p.length])
    if p.section == "square":
        return int(mujoco.mjtGeom.mjGEOM_BOX), np.array([0.5 * p.width, 0.5 * p.thickness, 0.5 * p.length])
    return None


def _sample_triangles(verts: np.ndarray, tris: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    a, b, c = (verts[tris[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(tris), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    return a[idx] + u[:, None] * (b - a)[idx] + v[:, None] * (c - a)[idx]


def surface_points(p: ObjectParams, n: int = 512, seed: int = 0) -> np.ndarray:
    """(n, 3) points on the object's surface in the object frame, uniform by area (primitives are exact, meshes are
    sampled on the hull's faces)."""
    rng = np.random.default_rng(seed)
    prim = primitive(p)
    if prim is None:
        verts, tris = _loft(p)
        return _sample_triangles(verts, tris, n, rng)
    hl = 0.5 * p.length
    if p.section == "round":
        r = 0.5 * p.width
        side, cap = 2 * np.pi * r * p.length, np.pi * r * r
        w = np.array([side, cap, cap])
        which = rng.choice(3, size=n, p=w / w.sum())
        ang = rng.uniform(0, 2 * np.pi, n)
        rad = np.where(which == 0, r, r * np.sqrt(rng.random(n)))
        z = np.where(which == 0, rng.uniform(-hl, hl, n), np.where(which == 1, hl, -hl))
        return np.column_stack([rad * np.cos(ang), rad * np.sin(ang), z])
    half = prim[1]
    areas = np.array([half[1] * half[2], half[0] * half[2], half[0] * half[1]] * 2)
    face = rng.choice(6, size=n, p=areas / areas.sum())
    pts = rng.uniform(-1, 1, (n, 3)) * half
    axis = face % 3
    pts[np.arange(n), axis] = np.where(face < 3, 1.0, -1.0) * half[axis]
    return pts


def com(p: ObjectParams) -> np.ndarray:
    """Centre of mass in the object frame: on the axis at (com_frac - 0.5) * length."""
    return np.array([0.0, 0.0, (p.com_frac - 0.5) * p.length])
