"""DexGO procedural objects (supermimic_mlx.dex.dexgo.objects): ranges, seeds, section mix, surface points, CoM, convexity."""

import numpy as np

from supermimic_mlx.dex.dexgo import objects as ob
from supermimic_mlx.dex.dexgo.objects import com, generate, mesh_vertices, primitive, surface_points
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects
from supermimic_mlx.dex.dexgo.objects import train_objects as _train_objects

ALL = _train_objects() + _test_objects()


def _key(p):
    return (p.section, p.length, p.width, p.thickness, p.taper, p.bulge, p.mass, p.friction, p.com_frac)


def test_ranges_and_seed():
    assert len(_train_objects()) == 123 and len(_test_objects()) == 46
    for p in ALL:
        assert 0.10 <= p.length <= 0.32 and 0.03 <= p.width <= 0.05 and 0.03 <= p.thickness <= 0.05
        assert 0.15 <= p.mass <= 0.30 and 0.5 <= p.friction <= 1.0 and 0.25 <= p.com_frac <= 0.75
        assert p.section in ("round", "square", "hex")
        assert p.taper == 1.0 or 0.6 <= p.taper <= 0.9
        assert p.bulge == 1.0 or 1.1 <= p.bulge <= 1.3
        assert not (p.taper != 1.0 and p.bulge != 1.0)
    assert generate(30, 5, "train") == generate(30, 5, "train")
    assert generate(30, 5, "train") != generate(30, 6, "train")
    assert {p.split for p in _train_objects()} == {"train"} and {p.split for p in _test_objects()} == {"test"}
    assert not {_key(p) for p in _train_objects()} & {_key(p) for p in _test_objects()}


def test_section_mix():
    assert {p.section for p in ALL} == {"round", "square", "hex"}
    taper = np.mean([p.taper != 1.0 for p in ALL])
    bulge = np.mean([p.bulge != 1.0 for p in ALL])
    assert 0.2 <= taper <= 0.47 and 0.07 <= bulge <= 0.27


def _planes(p):
    verts, tris = ob._loft(p)
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return verts, n, np.einsum("ij,ij->i", n, verts[tris[:, 0]])


def test_surface_points_on_surface():
    for p in ALL:
        pts = surface_points(p, 512, 3)
        assert pts.shape == (512, 3)
        assert np.array_equal(pts, surface_points(p, 512, 3))
        prim = primitive(p)
        if prim is None:
            verts, n, off = _planes(p)
            sd = pts @ n.T - off  # signed distance to every face plane (outward positive)
            assert sd.max() < 1e-6
            assert np.abs(sd).min(axis=1).max() < 1e-6
        elif p.section == "round":
            r, hl = prim[1]
            rad = np.hypot(pts[:, 0], pts[:, 1])
            assert np.all((np.abs(rad - r) < 1e-6) | (np.abs(np.abs(pts[:, 2]) - hl) < 1e-6))
            assert np.all(np.abs(pts[:, 2]) <= hl + 1e-9) and np.all(rad <= r + 1e-6)
        else:
            m = np.max(np.abs(pts) / prim[1], axis=1)
            assert np.allclose(m, 1.0, atol=1e-6)
            assert (
                np.allclose(
                    np.max(np.abs(pts[:, :2]), axis=1)[np.abs(pts[:, 2]) < prim[1][2] - 1e-9], 0.5 * p.width, atol=1e-6
                )
                or p.width != p.thickness
            )


def test_com_offset():
    for p in ALL:
        c = com(p)
        assert c.shape == (3,) and c[0] == 0 and c[1] == 0
        assert c[2] == (p.com_frac - 0.5) * p.length


def _volume(verts, tris):
    return abs(np.einsum("ij,ij->", verts[tris[:, 0]], np.cross(verts[tris[:, 1]], verts[tris[:, 2]]))) / 6.0


def test_mesh_is_convex():
    n_mesh = 0
    for p in ALL:
        verts = mesh_vertices(p)
        if verts is None:
            assert (p.section != "hex") and p.taper == 1.0 and p.bulge == 1.0
            continue
        n_mesh += 1
        v, n, off = _planes(p)
        assert np.array_equal(v, verts)
        assert (v @ n.T - off).max() < 1e-9  # every vertex on or inside every face plane: convex
        if p.taper == 1.0 and p.bulge == 1.0:
            area = np.sqrt(3.0) / 2.0 * p.width**2
            assert abs(_volume(v, ob._loft(p)[1]) - area * p.length) < 0.05 * area * p.length
    assert n_mesh > 0
    # lofted shapes have 16 rings; the round section is a 24-gon
    p = next(q for q in ALL if q.section == "round" and q.bulge != 1.0)
    assert len(mesh_vertices(p)) == 16 * 24
