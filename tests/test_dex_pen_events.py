"""Pen-spin events (supermimic_mlx.dex.pen.events): startup randomization per world, the 46-value simulator context,
the adaptive start sampler and its failure scores, resets from the reference frame, the pen wrench pulses, fingertip
bumps and the action freeze, against wuji-mjlab's pen_spin definitions (env_cfgs.py, mdp/events.py, commands.py,
actions.py, curriculums.py) and mjlab's dr helpers."""

import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from mujoco.batch import Batch

from supermimic_mlx import nprot
from supermimic_mlx.dex import assets as A
from supermimic_mlx.dex.pen.clips import PEN_DIR

pytestmark = pytest.mark.skipif(
    not (PEN_DIR / "clips" / "03_continuous_multi_axis" / "index.json").exists(),
    reason="the pen-spin clips are missing: run tools/download_dex_assets.sh first",
)

N_DR = 1024
G = 9.81
DT = 0.02


@pytest.fixture(scope="module")
def model():
    from supermimic_mlx.dex.scene import build_model

    return build_model("hand2-pen-spin")


@pytest.fixture(scope="module")
def store():
    from supermimic_mlx.dex.pen.clips import ClipStore, load_recipe

    return ClipStore(load_recipe("03"), A.PEN_MOUNT_POS, A.PEN_MOUNT_QUAT)


def make(model, store, n, randomize=True, seed=0, **cfg):
    from supermimic_mlx.dex.pen.events import PenEvents, PenEventsCfg

    b = Batch(model, n, nthread=min(8, max(1, n // 64)))
    return PenEvents(model, b, n, np.random.default_rng(seed), store, PenEventsCfg(**cfg), randomize=randomize), b


@pytest.fixture(scope="module")
def dr(model, store):
    ev, b = make(model, store, N_DR)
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


def uncorrelated(a, b):
    return abs(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]) < 0.1


def _tensor(inertia, iquat):
    R = nprot.quat_to_mat(iquat)
    return np.einsum("...ij,...j,...kj->...ik", R, inertia, R)


# ------------------------------------------------------------------ the brief's six
def test_level_zero_means_no_disturbance(model, store):
    """At the release's step 20,064 the curriculum is still 0: no wrench, bump, freeze or reset noise; at 1.0 all of
    them act (so the zero is not vacuous)."""
    n = 64
    ev, b = make(model, store, n)
    ev.startup()
    assert ev.level(20064) == 0.0 and ev.level(40000) == 0.0 and ev.level(140000) == 0.5
    assert ev.level(240000) == 1.0 and ev.level(10**7) == 1.0
    xfrc, qpos = b.bind("xfrc_applied"), b.bind("qpos")
    ids = np.arange(n)
    pen = ev.ix.pen_qadr

    def run(step):
        starts = ev.sample_starts(ids)
        out = ev.reset(ids, starts, step)
        b.forward()
        frame = store.index(starts.clip, np.maximum(starts.t0 - starts.hold, 0))
        moved = np.abs(qpos[:, pen : pen + 3] - store.pen_pos[frame]).max(-1) > 1e-9
        age, wrench, frozen = np.zeros(n, np.int64), 0.0, 0
        for _ in range(150):  # 3 s: past the 1 s pulse warm-up, several pulse and bump cycles
            fr = ev.freeze(step, age)
            frozen += int(fr.applied.sum())
            age += 1
            w = ev.disturb(step, age)
            assert w.shape == (n, 29, 6)
            np.testing.assert_array_equal(w, xfrc[:, ev.ix.wrench_bodies])
            wrench += float(np.abs(w).sum())
        return moved, out, wrench, frozen

    moved, out, wrench, frozen = run(20064)
    assert not moved.any() and (out["slide"] == 0).all() and (out["roll"] == 0).all()
    assert wrench == 0.0 and frozen == 0 and not xfrc.any()
    moved, out, wrench, frozen = run(240000)
    assert moved.mean() > 0.9 and wrench > 0 and frozen > 0


def test_sampler_mix(model, store):
    """One bin with failure score 1, the others 0: that bin is drawn with 0.2 / 360 + 0.8, every other with 0.2 / 360;
    the start frame falls inside the bin."""
    n = 4096
    ev, _ = make(model, store, n)
    nb = len(ev.bin_clip)
    assert nb == 360 and ev.cfg.bin_frames == 25
    k = 123
    ev.bin_scores[:] = 0.0
    ev.bin_scores[k] = 1.0
    p = ev.sampling_probabilities()
    np.testing.assert_allclose(p[k], 0.8 + 0.2 / nb)
    np.testing.assert_allclose(np.delete(p, k), 0.2 / nb)
    clip, t0 = [], []
    for _ in range(20):
        s = ev.sample_starts(np.arange(n))
        keep = s.hold == 0
        clip.append(s.clip[keep])
        t0.append(s.t0[keep])
    clip, t0 = np.concatenate(clip), np.concatenate(t0)
    in_k = (clip == ev.bin_clip[k]) & (t0 >= ev.bin_first[k]) & (t0 < ev.bin_stop[k])
    assert abs(in_k.mean() - (0.8 + 0.2 / nb)) < 0.006, in_k.mean()
    # the uniform share reaches every clip; start frames stay inside the clip's start slots (0 .. length - 2)
    assert len(np.unique(clip)) == len(store.clip_len)
    assert (t0 >= 0).all() and (t0 <= np.maximum(store.clip_len[clip] - 2, 0)).all()
    # all-zero scores: uniform over bins
    ev.bin_scores[:] = 0.0
    np.testing.assert_allclose(ev.sampling_probabilities(), 1.0 / nb)


def test_first_frame_hold_share(model, store):
    """15 % of the starts hold the clip's first frame for 0.5-3 s (25-150 steps): time = -hold, frame 0."""
    n = 4096
    ev, _ = make(model, store, n)
    s = [ev.sample_starts(np.arange(n)) for _ in range(20)]
    hold, t0 = np.concatenate([x.hold for x in s]), np.concatenate([x.t0 for x in s])
    held = hold > 0
    assert abs(held.mean() - 0.15) < 0.006, held.mean()
    assert (t0[held] == 0).all()
    assert hold[held].min() == 25 and hold[held].max() == 150
    assert np.isin(hold[held], np.arange(25, 151)).all()
    counts = np.bincount(hold[held] - 25, minlength=126)
    assert counts.min() > 0.5 * counts.mean()  # an integer uniform, not a bump
    # play (randomize=False): a uniform clip from its first frame after a 1 s hold, every time
    ev, _ = make(model, store, n, randomize=False)
    s = ev.sample_starts(np.arange(n))
    assert (s.t0 == 0).all() and (s.hold == 50).all() and len(np.unique(s.clip)) == len(store.clip_len)


def test_pen_com_offset_is_overwritten(model, dr):
    """Upstream bug kept: object_com_axial / _radial draw a COM offset, then object_mass (dr.pseudo_inertia, from the
    defaults) writes body_ipos back to the default: every world keeps the pen's default COM."""
    ev, b = dr
    pen = ev.ix.pen_body
    assert_uniform(ev.com_offset[:, 0], -0.04, 0.04)
    assert_uniform(ev.com_offset[:, 1:], -0.0005, 0.0005)
    ipos = b.expanded("body_ipos")
    np.testing.assert_array_equal(ipos[:, pen], np.broadcast_to(model.body_ipos[pen], (N_DR, 3)))
    # ... while the same event did scale the mass
    assert_log_uniform(b.expanded("body_mass")[:, pen] / model.body_mass[pen], 0.4, 1.6)


def test_pen_dimensions_and_inertia(model, dr):
    """randomize_pen_dimensions: diameter U(14, 16) mm, total length U(205, 265) mm, the 36 mm marker boxes moved to the
    ends; inertia for the world's mass spread uniformly over the new geometry (as MuJoCo compiles that pen), principal
    frame = body frame; bounds and the pen's bounding-volume tree recomputed."""
    ev, b = dr
    sh, bot, top = ev.ix.pen_geoms
    size, pos = b.expanded("geom_size"), b.expanded("geom_pos")
    radius, half = size[:, sh, 0], size[:, sh, 1]
    length = 2 * half + 0.072
    assert_uniform(2 * radius, 0.014, 0.016)
    assert_uniform(length, 0.205, 0.265)
    np.testing.assert_allclose(pos[:, top, 0], length / 2 - 0.018)
    np.testing.assert_allclose(pos[:, bot, 0], -(length / 2 - 0.018))
    np.testing.assert_array_equal(size[:, [bot, top]], np.broadcast_to(model.geom_size[[bot, top]], (N_DR, 2, 3)))
    np.testing.assert_allclose(b.expanded("geom_rbound")[:, sh], np.hypot(radius, half))
    np.testing.assert_allclose(b.expanded("geom_aabb")[:, sh, 3:], np.stack((radius, radius, half), -1))
    pen = ev.ix.pen_body
    mass, inertia, iquat = (b.expanded(f)[:, pen] for f in ("body_mass", "body_inertia", "body_iquat"))
    np.testing.assert_array_equal(iquat, np.broadcast_to([1.0, 0, 0, 0], (N_DR, 4)))
    for w in range(0, N_DR, 205):  # 5 worlds against a recompiled pen
        spec = mujoco.MjSpec.from_file(str(A.PEN_XML))
        shaft = spec.geom("cube")
        shaft.fromto = [-half[w], 0, 0, half[w], 0, 0]
        shaft.size[0] = radius[w]
        spec.geom("A_bottom").pos[0] = -(length[w] / 2 - 0.018)
        spec.geom("A_top").pos[0] = length[w] / 2 - 0.018
        m = spec.compile()
        ref = _tensor(m.body_inertia[1], m.body_iquat[1]) * mass[w] / m.body_mass[1]
        np.testing.assert_allclose(np.diag(inertia[w]), ref, rtol=1e-9, atol=1e-15)
    # the shaft's axial moment is ~1/166 of the transverse one at the nominal pen
    assert (inertia[:, 0] < inertia[:, 1] / 50).all() and (inertia[:, 1] == inertia[:, 2]).all()
    # set_const rebuilt each world's bounding-volume tree: its root spans the drawn pen (CPU MuJoCo's midphase reads it)
    root = model.body_bvhadr[pen]
    np.testing.assert_allclose(b.expanded("bvh_aabb")[:, root, 3], length / 2, rtol=1e-9)


def test_context_nominal_values(model, store):
    """randomize=False (play): no startup randomization; the context is upstream's at the nominal model: friction, mass,
    Kp and Kd ratios 1, the damping ratio 0.7 (6 of the 20 joints have no damping and count 0) and the size ratio 8/9
    (the cylinder's unused third size entry counts 0), then 40 gain ratios of 1."""
    n = 8
    ev, b = make(model, store, n, randomize=False)
    ev.startup()
    assert b.expanded("body_mass") is None and b.expanded("geom_size") is None
    ctx = ev.context()
    assert ctx.shape == (n, 46) and ctx.dtype == np.float32
    expect = np.array([1, 1, 1, 1, 0.7, 8 / 9] + [1] * 40, np.float32)
    np.testing.assert_allclose(ctx, np.broadcast_to(expect, (n, 46)), rtol=1e-6)
    np.testing.assert_array_equal(ev.encoder_bias(), np.zeros((n, 20)))
    np.testing.assert_array_equal(ev.effort_limits(), np.broadcast_to(model.actuator_forcerange[:, 1], (n, 20)))
    # play's pinned hardware pen (14.9 mm, 250 mm) is the compiled pen: skipping its dimension event changes nothing
    from supermimic_mlx.dex.pen.events import pen_inertia

    pen = ev.ix.pen_body
    axial, transverse = pen_inertia(0.0149 / 2, 0.250, model.body_mass[pen])
    ref = _tensor(model.body_inertia[pen], model.body_iquat[pen])
    np.testing.assert_allclose(np.diag([axial, transverse, transverse]), ref, rtol=1e-9, atol=1e-15)


# ------------------------------------------------------------------ the rest of the startup randomization
def test_context_follows_the_draws(model, dr):
    ev, b = dr
    ctx = ev.context().astype(np.float64)
    fr = b.expanded("geom_friction")[:, ev.ix.contact_geoms, 0]
    np.testing.assert_allclose(ctx[:, 0], (fr / 0.7).mean(-1), rtol=1e-6)
    pen = ev.ix.pen_body
    np.testing.assert_allclose(ctx[:, 1], b.expanded("body_mass")[:, pen] / model.body_mass[pen], rtol=1e-6)
    np.testing.assert_allclose(ctx[:, 2], ctx[:, 6:26].mean(-1), rtol=1e-5)
    np.testing.assert_allclose(ctx[:, 3], ctx[:, 26:46].mean(-1), rtol=1e-5)
    np.testing.assert_allclose(ctx[:, 4], 0.7, rtol=1e-6)  # dof_damping is not randomized
    size = b.expanded("geom_size")[:, ev.ix.pen_geoms[0]]
    np.testing.assert_allclose(ctx[:, 5], (size[:, 0] / 0.00745 + size[:, 1] / 0.089 + 6) / 9, rtol=1e-6)
    np.testing.assert_allclose(ctx[:, 6:26], ev.kp_scale, rtol=1e-6)
    np.testing.assert_allclose(ctx[:, 26:46], ev.kd_scale, rtol=1e-6)


def test_startup_hand_randomization(model, dr):
    """Friction (abs log-uniform per geom), torsional friction (x log-uniform), contact solver scales (one per world),
    PD gains, encoder bias, armature, frictionloss and effort limits, on the 26 contact geoms / 20 actuators, joints."""
    ev, b = dr
    ix = ev.ix
    names = [model.geom(g).name for g in ix.contact_geoms]
    assert len(names) == 26 and names[0] == "robot/right_palm_collision"
    assert all(n.startswith("robot/right_finger") and n.endswith("_col") for n in names[1:])
    fr = b.expanded("geom_friction")
    assert_log_uniform(fr[:, ix.contact_geoms, 0], 0.35, 1.4)
    assert_log_uniform(fr[:, ix.contact_geoms, 1] / model.geom_friction[ix.contact_geoms, 1], 0.5, 2.0)
    others = np.setdiff1d(np.arange(model.ngeom), ix.contact_geoms)
    np.testing.assert_array_equal(fr[:, others], np.broadcast_to(model.geom_friction[others], (N_DR, len(others), 3)))
    solref, solimp = b.expanded("geom_solref")[:, ix.contact_geoms], b.expanded("geom_solimp")[:, ix.contact_geoms]
    d_ref, d_imp = model.geom_solref[ix.contact_geoms], model.geom_solimp[ix.contact_geoms]
    for v, lo, hi in ((solref[..., 0] / d_ref[:, 0], 1.0, 2.0), (solref[..., 1] / d_ref[:, 1], 0.8, 1.2),
                      (solimp[..., 2] / d_imp[:, 2], 1.0, 2.0), (solimp[..., 0] / d_imp[:, 0], 0.5, 1.0)):  # fmt: skip
        assert np.allclose(v, v[:, :1])  # one scale per world for all the geoms
        assert_uniform(v[:, 0], lo, hi)
    a = ix.actuators
    gp, bp = b.expanded("actuator_gainprm"), b.expanded("actuator_biasprm")
    assert_log_uniform(gp[:, a, 0] / model.actuator_gainprm[a, 0], 0.9, 1.1)
    np.testing.assert_allclose(bp[:, a, 1], -gp[:, a, 0])
    assert_log_uniform(bp[:, a, 2] / model.actuator_biasprm[a, 2], 0.8, 1.1)
    assert_uniform(ev.encoder_bias(), -0.01, 0.01)
    d = ix.joint_dofadr
    assert_log_uniform(b.expanded("dof_armature")[:, d] / model.dof_armature[d], 0.5, 2.0)
    assert_uniform(b.expanded("dof_frictionloss")[:, d] / model.dof_frictionloss[d], 0.5, 1.5)
    lim = b.expanded("actuator_forcerange")[:, a]
    assert_uniform(lim[..., 1] / model.actuator_forcerange[a, 1], 0.7, 1.05)
    np.testing.assert_allclose(lim[..., 0], -lim[..., 1])
    np.testing.assert_array_equal(ev.effort_limits(), lim[..., 1])


def test_link_pseudo_inertia(model, dr):
    """robot_link_inertial: dr.pseudo_inertia on the 21 tracked links, density scale e^(2 alpha) with alpha U(-0.458,
    0.203) and an axis stretch d U(-0.2, 0.2) per axis: J' = (U L)(U L)^T with J = L L^T (mjlab's Cholesky route),
    decomposed into mass, COM, principal moments and frame. Other bodies keep their inertials."""
    ev, b = dr
    links = ev.ix.link_bodies
    assert [model.body(i).name for i in links][:2] == ["robot/right_palm_link", "robot/right_finger1_link1"]
    assert len(links) == 21
    mass, ipos, inertia, iquat = (b.expanded(f) for f in ("body_mass", "body_ipos", "body_inertia", "body_iquat"))
    alpha, d = ev.link_alpha, ev.link_stretch
    assert_uniform(alpha, -0.458, 0.203)
    assert_uniform(d, -0.2, 0.2)
    # reference: mjlab's algorithm, written out here with a 4x4 Cholesky factor
    m0, c0 = model.body_mass[links], model.body_ipos[links]
    I0 = _tensor(model.body_inertia[links], model.body_iquat[links])
    Io = I0 + m0[:, None, None] * ((c0 * c0).sum(-1)[:, None, None] * np.eye(3) - c0[:, :, None] * c0[:, None, :])
    J = np.zeros((len(links), 4, 4))
    J[:, :3, :3] = 0.5 * np.trace(Io, axis1=1, axis2=2)[:, None, None] * np.eye(3) - Io
    J[:, :3, 3] = J[:, 3, :3] = m0[:, None] * c0
    J[:, 3, 3] = m0
    U = np.zeros((N_DR, len(links), 4, 4))
    U[..., [0, 1, 2], [0, 1, 2]] = np.exp(d)
    U[..., 3, 3] = 1.0
    U *= np.exp(alpha)[..., None, None]
    L = U @ np.linalg.cholesky(J)
    Jn = L @ np.swapaxes(L, -1, -2)
    mn = Jn[..., 3, 3]
    cn = Jn[..., :3, 3] / mn[..., None]
    In = np.trace(Jn[..., :3, :3], axis1=-2, axis2=-1)[..., None, None] * np.eye(3) - Jn[..., :3, :3]
    cc = cn[..., :, None] * cn[..., None, :]
    In = In - mn[..., None, None] * ((cn * cn).sum(-1)[..., None, None] * np.eye(3) - cc)
    np.testing.assert_allclose(mass[:, links], mn, rtol=1e-12)
    np.testing.assert_allclose(ipos[:, links], cn, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(_tensor(inertia[:, links], iquat[:, links]), In, rtol=1e-7, atol=1e-16)
    assert (np.diff(inertia[:, links], axis=-1) >= 0).all()  # principal moments ascending, as mjlab's eigh
    pm = inertia[:, links]
    assert (pm[..., 0] + pm[..., 1] >= pm[..., 2] * (1 - 1e-9)).all()  # still a physical body
    assert_log_uniform(mass[:, links] / m0, math.exp(-0.916), math.exp(0.406))
    rest = np.setdiff1d(np.arange(model.nbody), np.append(links, ev.ix.pen_body))
    for f, v in (("body_mass", mass), ("body_inertia", inertia), ("body_ipos", ipos)):
        np.testing.assert_array_equal(v[:, rest], np.broadcast_to(getattr(model, f)[rest], v[:, rest].shape))


# ------------------------------------------------------------------ failure scores
def test_report_failures_ema(model, store):
    """An episode is one trial in every bin from its start bin to its last; the last takes the outcome. Outcomes fold
    into the scores every 40 steps with weight 1 - 0.99^trials (upstream's fold runs after that step's resets, so it
    shows from the next call)."""
    ev, _ = make(model, store, 4)
    c = 2
    first = np.flatnonzero(ev.bin_clip == c)
    b0 = first[0]
    starts = ev.sample_starts(np.arange(4))
    starts = starts._replace(clip=np.full(4, c), t0=np.array([10, 30, 10, 60]), hold=np.array([0, 0, 0, 0]))
    ev.reset(np.arange(4), starts, 0)
    # world 0: frames 10 -> 70 (bins b0..b0+2), dropped; world 1: 30 -> 40 (bin b0+1), survived to the clip end
    ev.report_failures(np.array([0, 1]), np.array([70, 40]), np.array([True, False]))
    for _ in range(39):
        ev.report_failures(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))
    assert not ev.bin_scores.any()  # the 40th step's fold is not applied yet
    ev.report_failures(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))
    s = ev.bin_scores
    np.testing.assert_allclose(s[b0 + 2], 0.01)  # 1 trial, 1 failure
    np.testing.assert_allclose(s[[b0, b0 + 1]], 0.0)  # survived: trials without failures
    assert np.count_nonzero(s) == 1
    # worlds 2, 3: three failing trials in bin b0 + 2 (one episode from b0, held starts count from frame 0)
    ev.reset(np.arange(4), starts._replace(t0=np.array([0, 0, 55, 0]), hold=np.array([0, 0, 0, 40])), 0)
    ev.report_failures(np.array([0, 2, 3]), np.array([60, 70, 52]), np.array([True, True, True]))
    for _ in range(40):
        ev.report_failures(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))
    w = 0.99**3
    s2 = w * 0.01 + (1 - w) * 1.0
    np.testing.assert_allclose(ev.bin_scores[b0 + 2], s2)
    np.testing.assert_allclose(ev.bin_scores[[b0, b0 + 1]], 0.0)  # worlds 0 and 3 passed through them
    # an episode that passes through bin b0 + 2 and ends later counts there as a survived trial
    ev.reset(np.array([1]), starts._replace(clip=np.array([c]), t0=np.array([10]), hold=np.array([0])), 0)
    ev.report_failures(np.array([1]), np.array([110]), np.array([True]))  # frames 10 -> 110: bins b0 .. b0 + 4
    for _ in range(40):
        ev.report_failures(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))
    np.testing.assert_allclose(ev.bin_scores[b0 + 2], 0.99 * s2)
    np.testing.assert_allclose(ev.bin_scores[b0 + 4], 0.01)


# ------------------------------------------------------------------ resets
def test_reset_writes_the_reference_frame(model, store):
    """Hand joints, their velocities, the palm mount and the pen's pose and world velocities from the start frame (zero
    velocities while holding); at curriculum 1 the pen slides U(+-2 cm) along its shaft and rolls U(+-20 deg) about it,
    the shaft line and the velocities unchanged. A reset clears xfrc_applied."""
    n = 2048
    ev, b = make(model, store, n)
    ev.startup()
    qpos, qvel, xfrc = b.bind("qpos"), b.bind("qvel"), b.bind("xfrc_applied")
    mpos, mquat = b.bind("mocap_pos"), b.bind("mocap_quat")
    ids = np.arange(n)
    xfrc[:] = 1.0
    starts = ev.sample_starts(ids)
    out = ev.reset(ids, starts, 10**6)
    time = starts.t0 - starts.hold
    np.testing.assert_array_equal(out["time"], time)
    np.testing.assert_array_equal(out["start"], store.clip_start[starts.clip])
    np.testing.assert_array_equal(out["length"], store.clip_len[starts.clip])
    frame = store.index(starts.clip, np.maximum(time, 0))
    moving = (time >= 0)[:, None]
    assert not xfrc.any()
    np.testing.assert_allclose(qpos[:, ev.ix.joint_qadr], store.qpos[frame], atol=1e-7)
    np.testing.assert_allclose(qvel[:, ev.ix.joint_dofadr], store.qvel[frame] * moving, atol=1e-6)
    np.testing.assert_allclose(mpos[:, 0], np.broadcast_to(A.PEN_MOUNT_POS, (n, 3)))
    np.testing.assert_allclose(mquat[:, 0], np.broadcast_to(A.PEN_MOUNT_QUAT, (n, 4)))
    a, v = ev.ix.pen_qadr, ev.ix.pen_dofadr
    p, q = qpos[:, a : a + 3], qpos[:, a + 3 : a + 7]
    R, R_ref = nprot.quat_to_mat(q), nprot.quat_to_mat(store.pen_quat[frame].astype(np.float64))
    assert (q[:, 0] >= 0).all()
    np.testing.assert_allclose(R[:, :, 0], R_ref[:, :, 0], atol=1e-6)  # the shaft keeps its direction
    dp = p - store.pen_pos[frame]
    slide = np.einsum("ni,ni->n", dp, R_ref[:, :, 0])
    np.testing.assert_allclose(dp, slide[:, None] * R_ref[:, :, 0], atol=1e-6)  # ... and its line
    np.testing.assert_allclose(slide, out["slide"], atol=1e-6)
    assert_uniform(out["slide"], -0.02, 0.02)
    dot = lambda u, w: np.einsum("ni,ni->n", u, w)  # noqa: E731
    roll = np.arctan2(dot(R_ref[:, :, 2], R[:, :, 1]), dot(R_ref[:, :, 1], R[:, :, 1]))
    np.testing.assert_allclose(roll, out["roll"], atol=1e-5)
    assert_uniform(out["roll"], -math.radians(20), math.radians(20))
    np.testing.assert_allclose(qvel[:, v : v + 3], store.pen_lin_vel[frame] * moving, atol=1e-6)
    w_world = np.einsum("nij,nj->ni", R, qvel[:, v + 3 : v + 6])  # the free joint's angular velocity is body-frame
    np.testing.assert_allclose(w_world, store.pen_ang_vel[frame] * moving, atol=1e-5)
    # half the curriculum, half the noise
    out = ev.reset(ids, ev.sample_starts(ids), 140000)
    assert np.abs(out["slide"]).max() <= 0.01 and np.abs(out["roll"]).max() <= math.radians(10)


# ------------------------------------------------------------------ disturbances
def _pulse_run(ev, b, step, steps=200):
    n = ev.N
    ids = np.arange(n)
    ev.reset(ids, ev.sample_starts(ids), step)
    b.forward()
    age = np.zeros(n, np.int64)
    out = []
    for _ in range(steps):
        age += 1
        out.append(ev.disturb(step, age).copy())
    return np.stack(out, 1)  # (n, steps, 29, 6)


def test_pen_wrench_pulses(model, dr):
    """apply_object_disturbance_wrench: nothing in the first 1 s; then pulses of (1-2) g x mass with up to 375 rad/s^2,
    a constant direction decaying to 2 % over the active 0.2-0.4 s, then 0.5-1.2 s of silence; x the curriculum."""
    ev, b = dr
    w = _pulse_run(ev, b, 10**6)
    pen = list(ev.ix.wrench_bodies).index(ev.ix.pen_body)
    f, tau = w[:, :, pen, :3], w[:, :, pen, 3:]
    assert not w[:, :49, pen].any()  # ages 1..49: warm-up
    assert (np.linalg.norm(f[:, 49], axis=-1) > 0).all()  # every world's first pulse starts at age 50
    mass = b.expanded("body_mass")[:, ev.ix.pen_body]
    on = np.linalg.norm(f, axis=-1) > 0
    start = on & ~np.concatenate((np.zeros((ev.N, 1), bool), on[:, :-1]), 1)
    acc = np.linalg.norm(f, axis=-1)[start] / np.repeat(mass, start.sum(1))
    assert acc.min() >= G * (1 - 1e-9) and acc.max() <= 2 * G * (1 + 1e-9)
    # torque = I_world alpha, |alpha| = mult / 2 x 375 with the force's mult: |alpha| / 375 = |a| / 2 g per pulse
    # (the principal frame is the body frame; no physics ran, so the pen's xquat is the one each pulse read)
    first = np.argmax(start, 1)
    n_ = np.arange(ev.N)
    R = nprot.quat_to_mat(b.bind("xquat")[:, ev.ix.pen_body])
    inertia = b.expanded("body_inertia")[:, ev.ix.pen_body]
    alpha = np.einsum("nij,nj->ni", R, np.einsum("nji,nj->ni", R, tau[n_, first]) / inertia)
    a1 = np.linalg.norm(f[n_, first], axis=-1) / mass
    np.testing.assert_allclose(np.linalg.norm(alpha, axis=-1) / 375, a1 / (2 * G), rtol=1e-9)
    assert uncorrelated(alpha[:, 0], f[n_, first, 0])  # an independent direction
    # decay: consecutive steps of one pulse keep the direction and shrink by 0.02^(dt / D), D in [0.2, 0.4]
    nxt = f[n_, first + 1]
    r = np.linalg.norm(nxt, axis=-1) / np.linalg.norm(f[n_, first], axis=-1)
    D = DT * np.log(0.02) / np.log(r)
    assert D.min() >= 0.2 - 1e-6 and D.max() <= 0.4 + 1e-6
    np.testing.assert_allclose(np.cross(nxt, f[n_, first]), 0.0, atol=1e-12)
    # active and silent phase lengths (steps)
    runs = []
    for k in range(ev.N):
        edges = np.flatnonzero(np.diff(on[k, 49:].astype(int)))
        runs.append(np.diff(np.concatenate(([0], edges + 1))))
    act = np.concatenate([r_[0::2] for r_ in runs])  # runs that ended inside the window; the first starts at age 50
    sil = np.concatenate([r_[1::2] for r_ in runs])
    assert act.min() >= 10 and act.max() <= 20
    assert sil.min() >= 25 and sil.max() <= 60
    # half the curriculum: half the linear acceleration
    w = _pulse_run(ev, b, 140000, steps=60)
    f = w[:, 49, pen, :3]
    acc = np.linalg.norm(f, axis=-1) / mass
    assert acc.min() >= G / 2 * (1 - 1e-9) and acc.max() <= G * (1 + 1e-9)


def test_fingertip_bumps(model, dr):
    """apply_link_random_force on the five link4 bodies: (0-4) g x mass x {2.8 thumb, 1.6 others} x curriculum, applied
    at a point within 0.9 x the link's bounding sphere (torque = offset x force), for 0.1-0.3 s, then 0.5-1.5 s off;
    each fingertip on its own clock, from the first step of an episode."""
    ev, b = dr
    w = _pulse_run(ev, b, 10**6)
    ids = [list(ev.ix.wrench_bodies).index(i) for i in ev.ix.bump_bodies]
    assert [model.body(i).name for i in ev.ix.bump_bodies] == [f"robot/right_finger{f}_link4" for f in range(1, 6)]
    f, tau = w[:, :, ids, :3], w[:, :, ids, 3:]
    others = np.setdiff1d(np.arange(29), ids + [list(ev.ix.wrench_bodies).index(ev.ix.pen_body)])
    assert not w[:, :, others].any()
    mass = b.expanded("body_mass")[:, ev.ix.bump_bodies]
    scale = np.array([2.8, 1.6, 1.6, 1.6, 1.6])
    acc = np.linalg.norm(f, axis=-1) / (mass * scale)[:, None, :]
    on = acc > 0
    assert acc.max() <= 4 * G * (1 + 1e-9) and acc[on].mean() > 1.6 * G  # U(0, 4) g, a mean of 2 g
    assert on[:, :10].any()  # no warm-up
    rb = np.array([model.geom_rbound[model.geom_bodyid == i].max() for i in ev.ix.bump_bodies])
    np.testing.assert_allclose(np.einsum("...i,...i->...", tau, f), 0.0, atol=1e-12)
    lever = np.linalg.norm(tau, axis=-1)[on] / np.linalg.norm(f, axis=-1)[on]
    assert lever.max() <= (0.9 * rb).max() * (1 + 1e-9)
    # the force is constant while on (no decay); phase lengths: on 5-15 steps, off >= 25 steps between bumps
    runs_on, runs_off = [], []
    for k in range(ev.N):
        for j in range(5):
            x = on[k, :, j].astype(int)
            edges = np.flatnonzero(np.diff(x)) + 1
            seg = np.split(np.arange(len(x)), edges)
            for s in seg[1:-1]:
                (runs_on if x[s[0]] else runs_off).append(len(s))
                if x[s[0]]:
                    assert np.ptp(f[k, s, j], axis=0).max() == 0.0
    assert min(runs_on) >= 5 and max(runs_on) <= 15
    assert min(runs_off) >= 24 and max(runs_off) <= 75
    # a reset seeds each clock with a random phase U(0, 1.5 s): the tips do not all fire on the first step
    assert on[:, 0].mean() < 0.05 and not (on[:, :, :1] == on).all()


# ------------------------------------------------------------------ the action freeze
def test_freeze_contract(model, store):
    """SingleHandResidualEMAAction's mask: per step, a world without an active freeze starts one with probability
    0.06 x curriculum on 3 random joints for U{1 .. max(round(1 + 4 x curriculum), 1)} steps; a freeze counts down at
    the start of each step and cannot restart on the step it expires; it is applied only once the world has an executed
    target (age > 0)."""
    from supermimic_mlx.dex.pen.events import freeze_max_steps, freeze_prob, freeze_step
    from supermimic_mlx.dex.pen.task import PenCfg

    cfg = PenCfg()
    assert freeze_prob(0.0, cfg) == 0.0 and freeze_prob(1.0, cfg) == pytest.approx(0.06)
    assert [freeze_max_steps(x, cfg) for x in (0.0, 0.375, 0.5, 0.625, 1.0)] == [1, 2, 3, 4, 5]  # round half to even
    rng = np.random.default_rng(0)
    n = 4096
    sure = replace(cfg, freeze_prob=1.0)
    frozen, left = np.zeros((n, 20), bool), np.zeros(n, np.int64)
    # the first step after a reset: freezes start but are not applied
    f = freeze_step(frozen, left, np.zeros(n, np.int64), 1.0, rng, sure)
    assert (f.frozen.sum(-1) == 3).all() and not f.applied.any()
    assert f.freeze_left.min() == 1 and f.freeze_left.max() == 5
    # from age 1 on the same freeze is applied for its remaining steps; it lifts on its expiry step, then (p = 1)
    # the next one starts
    k0 = f.freeze_left.copy()
    seen = np.zeros(n, np.int64)
    for age in range(1, 8):
        prev = f
        f = freeze_step(f.frozen, f.freeze_left, np.full(n, age), 1.0, rng, sure)
        np.testing.assert_array_equal(f.applied, f.frozen)  # valid from age 1
        cont = prev.freeze_left > 1
        np.testing.assert_array_equal(f.frozen[cont], prev.frozen[cont])  # the same joints while it lasts
        expired = prev.freeze_left == 1
        assert not f.frozen[expired].any() and (f.freeze_left[expired] == 0).all()  # no restart on the expiry step
        restart = prev.freeze_left == 0
        assert (f.frozen[restart].sum(-1) == 3).all()
        seen += f.applied.any(-1) & (age < k0)
    np.testing.assert_array_equal(seen, k0 - 1)  # the freeze drawn at age 0 lost its first step
    # rates at curriculum 0.5: 3 % of the idle steps start a freeze; durations 1..3
    frozen, left = np.zeros((n, 20), bool), np.zeros(n, np.int64)
    starts, idle, durations = 0, 0, []
    for _ in range(200):
        eligible = left == 0  # no freeze at the start of the step (one that expires now cannot restart)
        f = freeze_step(frozen, left, np.full(n, 5), 0.5, rng, cfg)
        new = eligible & (f.freeze_left > 0)
        idle += int(eligible.sum())
        starts += int(new.sum())
        durations.append(f.freeze_left[new])
        frozen, left = f.frozen, f.freeze_left
    assert abs(starts / idle - 0.03) < 0.003
    durations = np.concatenate(durations)
    assert set(np.unique(durations)) == {1, 2, 3}
    # level 0 never freezes
    f = freeze_step(np.zeros((n, 20), bool), np.zeros(n, np.int64), np.full(n, 5), 0.0, rng, cfg)
    assert not f.frozen.any() and not f.freeze_left.any()


def test_events_freeze_resets_with_the_world(model, store):
    """PenEvents.freeze keeps each world's freeze; a reset clears it (mjlab's action reset), play never freezes."""
    n = 256
    ev, _ = make(model, store, n)
    ev.startup()
    ids = np.arange(n)
    ev.reset(ids, ev.sample_starts(ids), 10**6)
    age = np.zeros(n, np.int64)
    for _ in range(60):
        f = ev.freeze(10**6, age)
        age += 1
    assert f.frozen.any()
    np.testing.assert_array_equal(f.applied, f.frozen & (age - 1 > 0)[:, None])
    busy = np.flatnonzero(f.freeze_left > 0)
    ev.reset(busy, ev.sample_starts(busy), 10**6)
    g = ev.freeze(0, np.zeros(n, np.int64))  # level 0: nothing new starts
    assert not g.frozen[busy].any() and not g.applied.any()
    ev, _ = make(model, store, n, randomize=False)
    ev.reset(ids, ev.sample_starts(ids), 10**6)
    assert not ev.freeze(10**6, np.full(n, 5)).applied.any()
    assert not ev.disturb(10**6, np.full(n, 100)).any()
