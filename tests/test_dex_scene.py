"""The plain-MuJoCo hand scenes equal mjlab's compile of the upstream task scenes (data/dex/<task>_scene_mjlab.npz,
from tools/build_dex_scene_mjlab.py), field by field.

mjlab's reference is compiled by MuJoCo 3.11, this port runs MuJoCo 4: fields whose layout changed between the two
are checked by what they mean instead: mesh geoms (MuJoCo re-expresses a mesh in its own frame, geom_pos / geom_quat
place that frame) by the pose of the mesh file's frame on its body; the rest of the version-dependent bookkeeping
(weld ids of a mocap tree, sensor evaluation stages, the control spec, BVH and derived bounds) is skipped.
"""

import os

import mujoco
import numpy as np
import pytest

from supermimic_mlx.dex import assets

VERSION_DEPENDENT = {
    "geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound", "geom_sameframe",  # mesh frames (checked below)
    "mesh_pos", "mesh_quat", "dof_length", "body_weldid", "sensor_needstage", "actuator_ctrlspec", "eq_data",
}  # fmt: skip


@pytest.fixture(scope="module", params=["hand1-reorient", "hand2-reorient", "hand2-pen-spin"])
def models(request):
    ref = os.path.join(assets.DATA_DIR, f"{request.param}_scene_mjlab.npz")
    if not os.path.exists(ref):
        pytest.skip("run tools/build_dex_scene_mjlab.py first")
    from supermimic_mlx.dex.scene import build_model

    return build_model(request.param), np.load(ref, allow_pickle=True)


def test_every_field_matches_mjlab(models):
    m, ref = models
    compared = 0
    for k in ref.files:
        if k in VERSION_DEPENDENT or not hasattr(m, k):
            continue
        a, b = np.asarray(getattr(m, k)), ref[k]
        if a.dtype.kind in "OUS":
            continue
        assert a.shape == b.shape, (k, a.shape, b.shape)
        assert np.allclose(a.astype(np.float64), b.astype(np.float64), atol=1e-6, rtol=1e-6), (k, np.abs(a - b).max())
        compared += 1
    assert compared > 190


def test_names_and_options_match(models):
    m, ref = models
    for kind, n, get in (("body", m.nbody, m.body), ("jnt", m.njnt, m.joint), ("geom", m.ngeom, m.geom), ("site", m.nsite, m.site),
                         ("actuator", m.nu, m.actuator), ("sensor", m.nsensor, m.sensor)):  # fmt: skip
        assert [get(i).name for i in range(n)] == list(ref[f"{kind}_names"]), kind
    for k in ("timestep", "integrator", "cone", "solver", "iterations", "ls_iterations", "tolerance", "ls_tolerance", "impratio",
              "jacobian", "disableflags", "enableflags", "gravity", "ccd_iterations"):  # fmt: skip
        assert np.allclose(np.asarray(getattr(m.opt, k), dtype=float), np.asarray(ref[f"opt_{k}"], dtype=float)), k


def test_mesh_geoms_place_the_same_file_geometry(models):
    """geom pose * inverse(mesh pose) = where the mesh file's frame sits on the body: equal in both builds."""
    m, ref = models

    def file_frame(gp, gq, mp, mq):
        ip, iq, op, oq = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
        mujoco.mju_negPose(ip, iq, mp, mq)
        mujoco.mju_mulPose(op, oq, gp, gq, ip, iq)
        return op, oq

    n = 0
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        a = file_frame(m.geom_pos[g], m.geom_quat[g], m.mesh_pos[m.geom_dataid[g]], m.mesh_quat[m.geom_dataid[g]])
        b = file_frame(ref["geom_pos"][g], ref["geom_quat"][g], ref["mesh_pos"][ref["geom_dataid"][g]], ref["mesh_quat"][ref["geom_dataid"][g]])
        assert np.abs(a[0] - b[0]).max() < 1e-9 and min(np.abs(a[1] - b[1]).max(), np.abs(a[1] + b[1]).max()) < 1e-9, m.geom(g).name
        n += 1
    assert n == int(np.sum(ref["geom_type"] == mujoco.mjtGeom.mjGEOM_MESH))  # the reference's own mesh count


def test_pen_scene_constants():
    """The palm sits at the fixed mount pose; the only sensors are the finger_collision set; nconmax / njmax and timing."""
    from supermimic_mlx.dex.scene import PEN_DECIMATION, PEN_OPTIONS, build_model, pen_spin_spec

    m = build_model("hand2-pen-spin")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    palm = d.body("robot/right_palm_link")
    assert np.allclose(palm.xpos, assets.PEN_MOUNT_POS) and np.allclose(palm.xquat, assets.PEN_MOUNT_QUAT)
    assert (PEN_OPTIONS.timestep, PEN_DECIMATION) == (0.005, 4)
    spec = pen_spin_spec()
    assert (spec.nconmax, spec.njmax) == (192, 4096)
    assert all(m.sensor(i).name.startswith("finger_collision_") for i in range(m.nsensor))
