"""Reorient events (supermimic_mlx.dex.events): startup randomization per world, reset poses, the interval push and
the curricula, against upstream's definitions (wuji-mjlab reorient_terms / mdp, mjlab dr)."""

import mujoco
import numpy as np
import pytest
from mujoco.batch import Batch

from supermimic_mlx import nprot
from supermimic_mlx.dex import assets as A
from supermimic_mlx.dex import scene as S
from supermimic_mlx.dex.events import (
    AdaptiveEpisodeCurriculum,
    ReorientCurriculum,
    ReorientEvents,
    ReorientEventsCfg,
    SuccessCurriculum,
    geom_bounds,
)

N_DR = 4096


@pytest.fixture(scope="module")
def model():
    return S.build_model("hand2-reorient")


def make(model, n, randomize=True, seed=0, **cfg):
    b = Batch(model, n, nthread=min(8, max(1, n // 8)))
    cfg.setdefault("max_common_steps", 1000)
    ev = ReorientEvents(model, b, n, np.random.default_rng(seed), ReorientEventsCfg(**cfg), randomize=randomize)
    return ev, b


@pytest.fixture(scope="module")
def dr(model):
    ev, b = make(model, N_DR)
    ev.startup()
    return ev, b


def assert_uniform(x, lo, hi):
    """Samples inside [lo, hi], spread to both ends, and uniform (Kolmogorov-Smirnov, ~1e-3 level)."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    n = len(x)
    assert x[0] >= lo - 1e-12 and x[-1] <= hi + 1e-12, (x[0], x[-1], lo, hi)
    assert x[0] - lo < 0.01 * (hi - lo) and hi - x[-1] < 0.01 * (hi - lo)
    cdf = (x - lo) / (hi - lo)
    k = np.arange(1, n + 1) / n
    D = max(np.abs(k - cdf).max(), np.abs(k - 1 / n - cdf).max())
    assert D < 1.95 / np.sqrt(n), D


def assert_log_uniform(x, lo, hi):
    assert_uniform(np.log(x), np.log(lo), np.log(hi))
    # mean of a log-uniform, (hi - lo) / ln(hi / lo), not the uniform's (lo + hi) / 2
    assert abs(np.mean(x) - (hi - lo) / np.log(hi / lo)) < 3e-3


def uncorrelated(a, b):
    return abs(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]) < 0.05


# ------------------------------------------------------------------ selections
def test_term_selections_resolve_as_upstream(model):
    ev, _ = make(model, 2)
    ix = ev.ix
    name = lambda t, i: mujoco.mj_id2name(model, t, i)  # noqa: E731
    G = mujoco.mjtObj.mjOBJ_GEOM
    fr = [name(G, i) for i in ix.friction_geoms]
    assert len(fr) == 26 and fr[0] == "robot/right_palm_collision" and all(n.endswith("_col") for n in fr[1:])
    assert len(ix.size_geoms) == 10 and (model.geom_type[ix.size_geoms] == mujoco.mjtGeom.mjGEOM_CAPSULE).all()
    assert [name(G, i) for i in ix.pad_geoms] == ["robot/" + n for n in
                                                  ("right_palm_collision", "right_finger1_link2_col", "right_finger1_link3_col",
                                                   "right_finger1_link4_col", "right_finger1_tip_sensor_col")]  # fmt: skip
    assert len(ix.finger_param_geoms) == 16 and not set(ix.finger_param_geoms) & set(ix.pad_geoms)
    assert name(mujoco.mjtObj.mjOBJ_BODY, ix.robot_bodies[0]) == "robot/mocap_base" and len(ix.robot_bodies) == 29
    assert len(ix.joints) == 20 and len(ix.actuators) == 20
    assert (model.actuator_trnid[ix.actuators, 0] == ix.joints).all()  # actuator order = joint order
    # body bounding volumes are not randomized: with at most one colliding geom per body MuJoCo never reads them
    assert (model.body_bvhnum <= 1).all()


# ------------------------------------------------------------------ startup distributions
def test_startup_object_com_offset(model, dr):
    ev, b = dr
    c = ev.ix.cube_body
    off = b.expanded("body_ipos")[:, c] - model.body_ipos[c]  # add
    assert_uniform(off, -0.003, 0.003)
    assert uncorrelated(off[:, 0], off[:, 1])
    # the cube is no longer a simple body; mj_setConst found its inertial frame off the body origin in every world
    assert (b.expanded("body_simple")[:, c] == 0).all()
    assert (b.expanded("body_sameframe")[:, c] == mujoco.mjtSameFrame.mjSAMEFRAME_BODYROT).all()


def test_startup_robot_friction(model, dr):
    ev, b = dr
    ids = ev.ix.friction_geoms
    fr = b.expanded("geom_friction")
    ratio = fr[:, ids, 0] / model.geom_friction[ids, 0]  # scale, axis 0 only, one draw per geom
    assert_uniform(ratio, 0.7, 1.3)
    assert uncorrelated(ratio[:, 0], ratio[:, 5])
    np.testing.assert_array_equal(fr[:, ids, 1:], np.broadcast_to(model.geom_friction[ids, 1:], fr[:, ids, 1:].shape))
    others = np.setdiff1d(np.arange(model.ngeom), ids)
    np.testing.assert_array_equal(fr[:, others], np.broadcast_to(model.geom_friction[others], fr[:, others].shape))


def test_startup_robot_geom_size(model, dr):
    ev, b = dr
    ids = ev.ix.size_geoms
    size = b.expanded("geom_size")
    ratio = size[:, ids, :2] / model.geom_size[ids, :2]
    np.testing.assert_allclose(ratio, np.broadcast_to(ratio[:, :1, :1], ratio.shape), rtol=1e-12)  # one scale per world
    assert_uniform(ratio[:, 0, 0], 0.97, 1.03)
    np.testing.assert_allclose(ratio[:, 0, 0], ev.geom_size_scale)
    assert (size[:, ids, 2] == 0).all()
    rb, half = geom_bounds(model.geom_type[ids], size[:, ids])
    np.testing.assert_allclose(b.expanded("geom_rbound")[:, ids], rb)
    np.testing.assert_allclose(b.expanded("geom_aabb")[:, ids, 3:], half)
    np.testing.assert_array_equal(b.expanded("geom_aabb")[:, ids, :3], 0.0)


def test_geom_bound_formula_is_mujocos(model):
    prim = np.flatnonzero(np.isin(model.geom_type, [2, 3, 4, 5, 6]))
    rb, half = geom_bounds(model.geom_type[prim], model.geom_size[prim])
    np.testing.assert_allclose(rb, model.geom_rbound[prim], rtol=1e-12)
    np.testing.assert_allclose(half, model.geom_aabb[prim, 3:], rtol=1e-12)


def test_randomized_geom_sizes_equal_a_recompiled_scene(model, dr):
    """World 0's capsules and cube, resized at runtime, equal MuJoCo's compile of the scene at those sizes."""
    ev, b = dr
    spec = S.hand2_reorient_spec()
    s_caps, s_cube = ev.geom_size_scale[0], ev.object_size_scale[0]
    for g in ev.ix.size_geoms:
        sg = spec.geom(model.geom(g).name)
        a, e = np.array(sg.fromto[:3]), np.array(sg.fromto[3:])
        mid = (a + e) / 2
        sg.fromto = np.concatenate((mid + s_caps * (a - mid), mid + s_caps * (e - mid)))
        sg.size = [sg.size[0] * s_caps, 0, 0]
    cube = spec.geom("object/cube")
    cube.size = np.array(cube.size) * s_cube
    ref = spec.compile()
    ids = np.append(ev.ix.size_geoms, ev.ix.cube_geom)
    for f in ("geom_size", "geom_rbound", "geom_aabb"):
        np.testing.assert_allclose(b.expanded(f)[0, ids], getattr(ref, f)[ids], rtol=1e-9, atol=1e-12, err_msg=f)
    np.testing.assert_allclose(model.geom_pos[ids], ref.geom_pos[ids], atol=1e-12)


def test_startup_contact_params(model, dr):
    ev, b = dr
    solref, solimp = b.expanded("geom_solref"), b.expanded("geom_solimp")
    for ids, width, scale in ((ev.ix.pad_geoms, (2.0, 5.0), ev.pad_contact_scale),
                              (ev.ix.finger_param_geoms, (1.0, 2.0), ev.finger_contact_scale)):  # fmt: skip
        cols = (solref[:, ids, 0] / model.geom_solref[ids, 0], solref[:, ids, 1] / model.geom_solref[ids, 1],
                solimp[:, ids, 2] / model.geom_solimp[ids, 2], solimp[:, ids, 0] / model.geom_solimp[ids, 0])  # fmt: skip
        for k, (r, rng_) in enumerate(zip(cols, ((1.0, 2.0), (0.8, 1.2), width, (0.5, 1.0)))):
            np.testing.assert_allclose(r, np.broadcast_to(r[:, :1], r.shape), rtol=1e-12)  # one scale per world
            assert_uniform(r[:, 0], *rng_)
            np.testing.assert_allclose(r[:, 0], scale[:, k])
        np.testing.assert_array_equal(solimp[:, ids][..., [1, 3, 4]], np.broadcast_to(model.geom_solimp[ids][:, [1, 3, 4]],
                                                                                         solimp[:, ids][..., [1, 3, 4]].shape))  # fmt: skip
    assert uncorrelated(ev.pad_contact_scale[:, 0], ev.finger_contact_scale[:, 0])
    others = np.setdiff1d(np.arange(model.ngeom), np.concatenate((ev.ix.pad_geoms, ev.ix.finger_param_geoms)))
    np.testing.assert_array_equal(solref[:, others], np.broadcast_to(model.geom_solref[others], solref[:, others].shape))


def test_startup_object_size_and_mass(model, dr):
    ev, b = dr
    g, c = ev.ix.cube_geom, ev.ix.cube_body
    size = b.expanded("geom_size")[:, g] / model.geom_size[g]
    np.testing.assert_allclose(size, np.broadcast_to(size[:, :1], size.shape), rtol=1e-12)
    assert_uniform(size[:, 0], 0.85, 1.15)
    vis = model.geom("object/cube_visual").id
    assert (b.expanded("geom_size")[:, vis] == model.geom_size[vis]).all()
    mass = b.expanded("body_mass")[:, c] / model.body_mass[c]
    assert_uniform(mass, 0.4, 1.6)
    np.testing.assert_allclose(b.expanded("body_inertia")[:, c] / model.body_inertia[c], np.repeat(mass[:, None], 3, 1))
    assert uncorrelated(size[:, 0], mass)  # upstream: no density coupling between the two events


def test_startup_pd_gains_log_uniform(model, dr):
    ev, b = dr
    a = ev.ix.actuators
    gp, bp = b.expanded("actuator_gainprm"), b.expanded("actuator_biasprm")
    kp, kd = gp[:, a, 0] / model.actuator_gainprm[a, 0], bp[:, a, 2] / model.actuator_biasprm[a, 2]
    assert_log_uniform(kp, 0.75, 1.5)
    assert_log_uniform(kd, 0.5, 2.0)
    assert uncorrelated(kp, kd) and uncorrelated(kp[:, 0], kp[:, 1])
    np.testing.assert_allclose(bp[:, a, 1], -gp[:, a, 0])  # still a position actuator: biasprm[1] = -kp
    np.testing.assert_array_equal(gp[:, a, 1:], np.broadcast_to(model.actuator_gainprm[a, 1:], gp[:, a, 1:].shape))


def test_startup_armature_and_encoder_bias(model, dr):
    ev, b = dr
    dof = ev.ix.joint_dofadr
    arm = b.expanded("dof_armature")
    assert_uniform(arm[:, dof] / model.dof_armature[dof], 0.75, 1.3)
    assert (arm[:, ev.ix.cube_dofadr : ev.ix.cube_dofadr + 6] == 0).all()
    assert ev.encoder_bias().shape == (N_DR, 20)
    assert_uniform(ev.encoder_bias(), -0.01, 0.01)


def test_startup_link_inertia_and_mass(model, dr):
    ev, b = dr
    bodies = ev.ix.robot_bodies
    live = bodies[model.body_mass[bodies] > 0]
    assert len(live) == 27  # mocap_base and the tag frame are massless (their draws multiply 0)
    inertia = b.expanded("body_inertia")[:, live] / model.body_inertia[live]
    mass = b.expanded("body_mass")[:, live] / model.body_mass[live]
    assert_uniform(inertia, 0.4, 1.5)  # one draw per body and principal axis
    assert uncorrelated(inertia[..., 0], inertia[..., 1])
    assert_uniform(mass, 0.4, 1.5)  # dr.body_mass: inertia not rescaled with it
    assert uncorrelated(mass, inertia[..., 0])


def test_set_const_per_world(model, dr):
    ev, b = dr
    c = ev.ix.cube_body
    np.testing.assert_allclose(b.expanded("body_subtreemass")[:, c], b.expanded("body_mass")[:, c])
    palm = model.body("robot/right_palm_link").id
    sub = b.expanded("body_subtreemass")[:, palm]
    hand = [i for i in range(model.nbody) if i >= palm and model.body(i).name.startswith("robot/")]
    np.testing.assert_allclose(sub, b.expanded("body_mass")[:, hand].sum(-1))
    # translational inverse weight of the free cube ~ 1 / mass (the 3 mm COM offset couples rotation a little)
    inv = b.expanded("dof_invweight0")[:, ev.ix.cube_dofadr]
    np.testing.assert_allclose(inv * b.expanded("body_mass")[:, c], 1.0, rtol=0.1)
    assert b.expanded("dof_invweight0")[:, 0].std() > 0


def _free_cube(ev, b, steps=20):
    """Worlds' cube far from the hand, spinning; its pose and velocity after ``steps`` substeps."""
    cq, cv = ev.ix.cube_qadr, ev.ix.cube_dofadr
    q0 = np.array([1.0, 1.0, 2.0, 0.9, 0.1, -0.3, 0.2])
    q0[3:] /= np.linalg.norm(q0[3:])
    v0 = np.array([0.1, -0.2, 0.3, 20.0, -9.0, 5.0])
    ev.qpos[:, cq : cq + 7], ev.qvel[:, cv : cv + 6] = q0, v0
    b.step(nstep=steps)
    return q0, v0, ev.qpos[:, cq : cq + 7].copy(), ev.qvel[:, cv : cv + 6].copy()


def _cube_model(ipos, mass, inertia, compiled_offset):
    """A lone free cube: compiled with its COM offset (exact physics), or compiled at the body origin and offset
    afterwards as mjlab's body_com_offset + set_const do upstream."""
    pos = ipos if compiled_offset else np.zeros(3)
    xml = f"""<mujoco><option timestep="0.01" integrator="implicitfast"/><worldbody><body name="c"><freejoint/>
      <inertial pos="{' '.join(map(str, pos))}" mass="{mass}" diaginertia="{' '.join(map(str, inertia))}"/>
      </body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    if not compiled_offset:
        m.body_ipos[1], m.body_simple[1], m.dof_simplenum[:] = ipos, 0, 0
        mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def _run(m, q0, v0, steps=20):
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = q0, v0
    for _ in range(steps):
        mujoco.mj_step(m, d)
    return d.qpos.copy(), d.qvel.copy()


def test_com_offset_dynamics_as_upstream(model):
    """The scene's cube (compiled simple, as mjlab compiles it) with a randomized COM offset moves as a cube offset
    after compile does: the offset is in the kinematics, the mass matrix keeps its diagonal layout (MuJoCo Warp's
    behaviour upstream, measured to 0.003 rad/s), unlike a cube compiled with the offset."""
    ev, b = make(model, 2, seed=3)
    ev.startup()
    ev.reset(np.arange(2))
    c = ev.ix.cube_body
    ipos, mass, inertia = (b.expanded(f)[0, c].copy() for f in ("body_ipos", "body_mass", "body_inertia"))
    q0, v0, q, v = _free_cube(ev, b)
    up_q, up_v = _run(_cube_model(ipos, mass, inertia, compiled_offset=False), q0, v0)
    np.testing.assert_allclose(q[0], up_q, atol=1e-9)
    np.testing.assert_allclose(v[0], up_v, atol=1e-8)
    _, exact_v = _run(_cube_model(ipos, mass, inertia, compiled_offset=True), q0, v0)
    assert np.abs(v[0] - exact_v).max() > 1.0  # upstream's dropped coupling: gravity at the COM spins the free cube
    b.forward()
    xpos, xipos = b.bind("xpos"), b.bind("xipos")
    b.forward()
    off = np.einsum("nij,nj->ni", nprot.quat_to_mat(ev.qpos[:, ev.ix.cube_qadr + 3 : ev.ix.cube_qadr + 7]), b.expanded("body_ipos")[:, c])
    np.testing.assert_allclose(xipos[:, c] - xpos[:, c], off, atol=1e-12)  # the offset is in the kinematics


def test_com_offset_dynamics_exact_with_a_non_simple_cube():
    """With the cube compiled simple = 0 the same events give exact rigid-body physics."""
    spec = S.hand2_reorient_spec()
    spec.body("object/cube").simple = 0
    m = spec.compile()
    S.REORIENT_OPTIONS.apply(m)
    ev, b = make(m, 2, seed=3)
    ev.startup()
    ev.reset(np.arange(2))
    c = ev.ix.cube_body
    ipos, mass, inertia = (b.expanded(f)[0, c].copy() for f in ("body_ipos", "body_mass", "body_inertia"))
    q0, v0, q, v = _free_cube(ev, b)
    exact_q, exact_v = _run(_cube_model(ipos, mass, inertia, compiled_offset=True), q0, v0)
    np.testing.assert_allclose(q[0], exact_q, atol=1e-9)
    np.testing.assert_allclose(v[0], exact_v, atol=1e-8)
    assert np.abs(q[1] - exact_q).max() > 1e-4  # world 1 has its own offset / mass / inertia


def test_context_layout(model, dr):
    ev, _ = dr
    s, g, x = ev.summary_ratios(), ev.gain_ratios(), ev.context()
    assert s.shape == (N_DR, 6) and g.shape == (N_DR, 40) and x.shape == (N_DR, 46) and x.dtype == np.float32
    expect = np.stack((ev.friction_scale.mean(1), ev.object_mass_scale, ev.kp_scale.mean(1), ev.kd_scale.mean(1),
                       np.zeros(N_DR), ev.object_size_scale), -1)  # fmt: skip
    np.testing.assert_allclose(s, expect, rtol=1e-6)
    np.testing.assert_allclose(g, np.concatenate((ev.kp_scale, ev.kd_scale), -1), rtol=1e-6)
    np.testing.assert_array_equal(x, np.concatenate((s, g), -1))


def test_play_mode_strips_randomization(model):
    ev, b = make(model, 64, randomize=False)
    ev.startup()
    for f in ("geom_friction", "geom_size", "body_mass", "actuator_gainprm", "dof_armature"):
        assert b.expanded(f) is None
    np.testing.assert_array_equal(ev.summary_ratios(), np.broadcast_to([1, 1, 1, 1, 0, 1], (64, 6)))
    np.testing.assert_array_equal(ev.gain_ratios(), 1.0)
    np.testing.assert_array_equal(ev.encoder_bias(), 0.0)
    r = ev.reset(np.arange(64))  # the reset events stay (pitch, joints, cube pose)
    assert r["pitch"].std() > 0.05
    b.forward()
    qv = ev.qvel.copy()
    ev.time_left[:] = 0.0
    out = ev.disturbance(10**6, np.full(64, 10**4))
    assert not out["fired"].any() and (ev.qvel == qv).all() and (ev.pert_vel == 0).all()


# ------------------------------------------------------------------ resets
def test_reset_poses_valid(model):
    n = 512
    ev, b = make(model, n, seed=1)
    ev.startup()
    ev.pert_dir[:], ev.pert_vel[:], ev.prev_joint_vel[:] = 1.0, 1.0, 1.0
    r = ev.reset(np.arange(n))
    ix = ev.ix
    q = ev.qpos[:, ix.joint_qadr]
    np.testing.assert_array_equal(q, r["joint_pos"])
    assert (q >= ev.soft_lo - 1e-12).all() and (q <= ev.soft_hi + 1e-12).all()
    lo, hi = model.jnt_range[ix.joints].T
    assert (q > lo).all() and (q < hi).all()
    off = q - ev.default_joint_pos
    k = np.array([int(nm[-1]) for nm in ix.joint_names])
    np.testing.assert_array_equal(off[:, k == 2], 0.0)
    assert_uniform(off[:, k != 2], -0.3, -0.1)  # no default pose is near a soft limit, so nothing is clipped
    assert (ev.qvel == 0).all() and (b.bind("ctrl") == 0).all()
    # palm: a world-Y pitch about the mount pivot, which stays fixed (at world (0, 0, 0.5))
    pivot = r["palm_pos"] + nprot.quat_to_mat(r["palm_quat"]) @ np.asarray(A.REORIENT_HAND2_MOUNT_POS)
    np.testing.assert_allclose(pivot, np.broadcast_to([0.0, 0.0, 0.5], pivot.shape), atol=1e-6)
    dR = nprot.quat_to_mat(r["palm_quat"]) @ nprot.quat_to_mat(np.asarray(A.REORIENT_HAND2_ROOT_ROT)).T
    np.testing.assert_allclose(dR[:, :, 1], np.broadcast_to([0, 1, 0], (n, 3)), atol=1e-12)  # axis = world Y
    assert_uniform(np.arctan2(dR[:, 0, 2], dR[:, 0, 0]), -0.4, 0.1)
    np.testing.assert_allclose(ev.mocap_pos[:, ix.mocap_id], r["palm_pos"])
    # cube: uniform orientation, init position +/- 1 cm
    cq = ix.cube_qadr
    np.testing.assert_allclose(np.linalg.norm(ev.qpos[:, cq + 3 : cq + 7], axis=-1), 1.0)
    assert np.abs(nprot.quat_to_mat(r["cube_quat"]).mean(0)).max() < 0.06  # E[R] = 0 for uniform rotations
    assert_uniform(ev.qpos[:, cq : cq + 3] - np.asarray(A.REORIENT_HAND2_CUBE_INIT_POS), -0.01, 0.01)
    assert (ev.pert_dir == 0).all() and (ev.pert_vel == 0).all() and (ev.prev_joint_vel == 0).all()
    assert_uniform(ev.time_left, 0.6, 1.8)
    # in reach: the cube starts 0-6 cm above the palm, inside the cage, and stays in the hand at the reset pose
    b.forward()
    gp, gc = model.geom("robot/right_palm_collision").id, ix.cube_geom
    for i in range(0, n, 32):
        mi, di = b.get_model(i), b.get_data(i)
        mujoco.mj_forward(mi, di)
        assert 0.0 < mujoco.mj_geomDistance(mi, di, gp, gc, 0.2, None) < 0.06
    b.bind("ctrl")[:] = r["joint_pos"]
    xpos = b.bind("xpos")
    b.step(nstep=100)  # 1 s
    b.forward()
    palm = model.body("robot/right_palm_link").id
    rel = np.einsum("nji,nj->ni", nprot.quat_to_mat(r["palm_quat"]), xpos[:, ix.cube_body] - xpos[:, palm])
    # palm frame: x across the palm, y the palm normal, z along the fingers (negative); held by the cage pose alone
    in_hand = (np.abs(rel[:, 0]) < 0.05) & (rel[:, 1] > 0.02) & (rel[:, 1] < 0.08) & (rel[:, 2] > -0.14) & (rel[:, 2] < -0.02)
    assert in_hand.mean() >= 0.98, in_hand.mean()


def test_reset_subset_leaves_other_worlds(model):
    ev, b = make(model, 16, seed=2)
    ev.startup()
    ev.reset(np.arange(16))
    b.step(nstep=4)
    qp, mp = ev.qpos.copy(), ev.mocap_pos.copy()
    mask = np.zeros(16, bool)
    mask[[3, 7]] = True
    r = ev.reset(mask)
    np.testing.assert_array_equal(r["ids"], [3, 7])
    keep = ~mask
    np.testing.assert_array_equal(ev.qpos[keep], qp[keep])
    np.testing.assert_array_equal(ev.mocap_pos[keep], mp[keep])
    assert (ev.qpos[mask] != qp[mask]).any()


# ------------------------------------------------------------------ interval push
def test_linear_progress(model):
    ev, _ = make(model, 2, max_common_steps=1000)
    for step, want in ((0, 0.0), (50, 0.0), (425, 0.5), (799, 749 / 750), (800, 1.0), (10**6, 1.0)):
        assert ev.linear_progress(step) == pytest.approx(want)
    assert ev.current_max_speed(425, adaptive_scale=0.4) == pytest.approx(0.05 + 0.1 * 0.5 * 0.4)
    ev2, _ = make(model, 2, use_time_ramp=False)
    assert ev2.current_max_speed(0, adaptive_scale=1.0) == pytest.approx(0.15)
    ev3, _ = make(model, 2, max_common_steps=None)
    with pytest.raises(ValueError):
        ev3.linear_progress(0)


def test_disturbance_timers_warmup_and_caches(model):
    n = 64
    ev, b = make(model, n, seed=4)
    ev.reset(np.arange(n))
    b.forward()
    dt = ev.cfg.step_dt
    assert dt == 0.02
    ev.time_left[:32], ev.time_left[32:] = 0.01, 10.0
    ev.pert_dir[:], ev.pert_vel[:] = 7.0, 7.0
    ep = np.full(n, 200)  # 4 s
    ep[:16] = 149  # 2.98 s: before the 3 s warm-up
    qv = ev.qvel.copy()
    out = ev.disturbance(10**6, ep)
    fired, active = np.arange(n) < 32, (np.arange(n) >= 16) & (np.arange(n) < 32)
    np.testing.assert_array_equal(out["fired"], fired)
    np.testing.assert_array_equal(out["active"], active)
    assert ((ev.time_left[fired] >= 0.6) & (ev.time_left[fired] <= 1.8)).all()
    np.testing.assert_allclose(ev.time_left[~fired], 10.0 - dt)
    np.testing.assert_array_equal(ev.pert_dir[:16], 0.0)  # fired in the warm-up: caches cleared, no push
    np.testing.assert_array_equal(ev.pert_vel[:16], 0.0)
    np.testing.assert_array_equal(ev.qvel[:16], qv[:16])
    np.testing.assert_array_equal(ev.pert_dir[32:], 7.0)  # not fired: the last push stays cached
    np.testing.assert_allclose(np.linalg.norm(ev.pert_dir[active], axis=-1), 1.0)
    np.testing.assert_allclose(ev.pert_vel[active, :3], out["velocity"][active])
    np.testing.assert_array_equal(ev.pert_vel[active, 3:], 0.0)
    speed = np.linalg.norm(out["velocity"][active], axis=-1)
    np.testing.assert_allclose(ev.pert_dir[active] * speed[:, None], out["velocity"][active])
    assert ((speed >= 0.05) & (speed <= 0.05 + 0.1 * ev.curriculum.adaptive.scale + 1e-12)).all()


def test_disturbance_adds_push_to_cube_velocity(model):
    """With current derived fields (after forward) the push adds exactly to the cube's linear velocity."""
    n = 32
    ev, b = make(model, n, seed=5)
    ev.reset(np.arange(n))
    cv = ev.ix.cube_dofadr
    ev.qvel[:, cv : cv + 6] = np.random.default_rng(0).normal(0, 0.3, (n, 6))
    b.forward()
    qv = ev.qvel.copy()
    ev.time_left[:] = 0.0
    out = ev.disturbance(10**6, np.full(n, 1000))
    assert out["active"].all()
    np.testing.assert_allclose(ev.qvel[:, cv : cv + 3] - qv[:, cv : cv + 3], out["velocity"], atol=1e-12)
    np.testing.assert_allclose(ev.qvel[:, cv + 3 : cv + 6], qv[:, cv + 3 : cv + 6], atol=1e-12)
    np.testing.assert_allclose(out["dlin_w"], out["velocity"], atol=1e-12)
    np.testing.assert_allclose(out["dang_w"], 0.0, atol=1e-12)
    np.testing.assert_array_equal(np.delete(ev.qvel, np.s_[cv : cv + 6], 1), np.delete(qv, np.s_[cv : cv + 6], 1))


def test_disturbance_uses_last_substep_velocity_as_upstream(model):
    """After batch.step the push lands on the cube velocity of one substep earlier (mjlab reads stale cvel)."""
    n, dec = 8, 2
    ev, b = make(model, n, seed=6)
    ref = Batch(model, n, nthread=1)
    ev.reset(np.arange(n))
    cq, cv = ev.ix.cube_qadr, ev.ix.cube_dofadr
    ev.qvel[:, cv : cv + 6] = np.random.default_rng(1).normal(0, 0.5, (n, 6))
    rq, rv, rm = ref.bind("qpos"), ref.bind("qvel"), ref.bind("mocap_quat")
    rq[:], rv[:], rm[:], ref.bind("mocap_pos")[:] = ev.qpos, ev.qvel, ev.mocap_quat, ev.mocap_pos
    b.step(nstep=dec)
    ref.step(nstep=dec - 1)
    v_prev, quat_prev = rv[:, cv : cv + 6].copy(), rq[:, cq + 3 : cq + 7].copy()
    ref.step(nstep=1)
    np.testing.assert_array_equal(ev.qvel, rv)  # same physics
    ev.time_left[:] = 0.0
    out = ev.disturbance(10**6, np.full(n, 1000))
    R_now, R_prev = nprot.quat_to_mat(ev.qpos[:, cq + 3 : cq + 7]), nprot.quat_to_mat(quat_prev)
    np.testing.assert_allclose(ev.qvel[:, cv : cv + 3], v_prev[:, :3] + out["velocity"], atol=1e-9)
    w_prev = np.einsum("nij,nj->ni", R_prev, v_prev[:, 3:])
    np.testing.assert_allclose(ev.qvel[:, cv + 3 : cv + 6], np.einsum("nji,nj->ni", R_now, w_prev), atol=1e-9)
    np.testing.assert_allclose(out["dlin_w"], ev.qvel[:, cv : cv + 3] - rv[:, cv : cv + 3], atol=1e-12)
    assert np.abs(out["dlin_w"] - out["velocity"]).max() > 1e-3  # the reverted substep is part of the recorded push


def test_disturbance_speed_and_direction_distribution(model):
    n = 4096
    ev, _ = make(model, n, seed=7, max_common_steps=1000)
    ev.curriculum.adaptive.set_level(0.6)
    ev.time_left[:] = 0.0
    out = ev.disturbance(425, np.full(n, 1000))  # linear progress 0.5
    speed = np.linalg.norm(out["velocity"], axis=-1)
    assert_uniform(speed, 0.05, 0.05 + 0.1 * 0.5 * 0.6)
    d = ev.pert_dir
    assert np.abs(d.mean(0)).max() < 0.05
    np.testing.assert_allclose(d.T @ d / n, np.eye(3) / 3, atol=0.03)
    ev.time_left[:] = 0.0
    out = ev.disturbance(0, np.full(n, 1000))  # before the time ramp: the minimum speed
    np.testing.assert_allclose(np.linalg.norm(out["velocity"], axis=-1), 0.05)


def test_disturbance_interval_statistics(model):
    n, steps = 256, 1500
    ev, b = make(model, n, seed=8)
    ev.reset(np.arange(n))
    b.forward()
    fires = np.zeros((steps, n), bool)
    for t in range(steps):
        fires[t] = ev.disturbance(10**6, np.full(n, 10**4))["fired"]
    gaps = np.concatenate([np.diff(np.flatnonzero(fires[:, i])) for i in range(n)])
    assert gaps.min() >= 30 and gaps.max() <= 90  # U(0.6, 1.8) s in 20 ms steps
    assert abs(gaps.mean() - 60.5) < 1.0


# ------------------------------------------------------------------ curricula
def test_success_curriculum_hand_computed():
    c = SuccessCurriculum(num_envs=4, count_threshold=3, delta_per_loop=0.08)  # +/- 0.02 per ended episode
    assert c.level == 0.0
    s = c.update([3, 5, 1])
    assert c.level == pytest.approx(0.02) and s["delta"] == pytest.approx(0.02) and s["success_env_frac"] == pytest.approx(2 / 3)
    c.update([0, 0])
    assert c.level == 0.0  # 0.02 - 0.04, clipped at 0
    c.set_level(0.99)
    c.update([4])
    assert c.level == 1.0  # clipped at 1
    c.update([])
    assert c.level == 1.0


def test_adaptive_curriculum_hand_computed():
    c = AdaptiveEpisodeCurriculum(num_envs=4, target_steps=2000, inc_rate=0.1, dec_rate=0.2, min_scale=0.05)
    assert c.level == c.scale == 0.05
    # time-out at 2000, drop at 500, drop after the target at 2100, time-out before the target at 1000
    s = c.update([2000, 500, 2100, 1000], [False, True, True, False])
    # (0.1 + 0.1 - 0.2 * (1 - 500 / 2000)) / 4 = 0.0125
    assert s["delta"] == pytest.approx(0.0125) and c.level == pytest.approx(0.0625) and c.scale == c.level
    c.update([0, 1000], [True, True])  # -(0.2 + 0.1) / 4 = -0.075: clipped at min_scale
    assert c.level == 0.05
    c2 = AdaptiveEpisodeCurriculum(num_envs=4, target_steps=2000, drop_gamma=2.0)
    c2.set_level(0.5)
    c2.update([1000], [True])  # -0.2 * 0.5^2 / 4
    assert c2.level == pytest.approx(0.5 - 0.0125)
    c2.set_level(1.0, apply=False)  # upstream: an assigned level reaches the push at the next update
    assert c2.scale == pytest.approx(0.4875)
    c2.update([], [])
    assert c2.scale == 1.0
    c2.update([2500] * 4, [False] * 4)
    assert c2.level == 1.0


def test_curriculum_container_and_push_scale(model):
    assert ReorientEventsCfg().episode_target_steps == 2000 and ReorientEventsCfg(control_hz=20).episode_target_steps == 800
    assert ReorientEventsCfg().decimation == 2 and ReorientEventsCfg(control_hz=20).decimation == 5
    with pytest.raises(ValueError):
        ReorientEventsCfg(control_hz=50, decimation=5)
    cur = ReorientCurriculum(ReorientEventsCfg(), num_envs=10)
    out = cur.update([3, 0], [2000, 100], [False, True])  # success +-0.008; adaptive (0.1 - 0.2 * 0.95) / 10 < 0
    assert set(out) == {"success_curriculum", "adaptive_episode"}
    assert cur.levels() == {"success": 0.0, "adaptive": 0.05, "adaptive_scale": 0.05}
    cur.update([3, 4], [2000, 2500], [False, False])
    assert cur.levels() == pytest.approx({"success": 0.016, "adaptive": 0.07, "adaptive_scale": 0.07})
    st = cur.state()
    cur2 = ReorientCurriculum(ReorientEventsCfg(), num_envs=10)
    cur2.load_state(st)
    assert cur2.state() == st
    ev, _ = make(model, 8, max_common_steps=1000)
    ev.curriculum.set_levels(success=0.5, adaptive=0.3)
    assert ev.current_max_speed(10**6) == pytest.approx(0.05 + 0.1 * 0.3)
