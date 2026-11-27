"""The MLX pen-spin task model (supermimic_mlx.dex.pen.task, .camera): the residual EMA controller, the reference's
first-frame hold, the observation layout, the shaft-only axis points, the overcurrent charge and the camera model's
lag and dropout chain (simulator and imagination versions)."""

import math

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.dex import assets
from supermimic_mlx.dex.pen.clips import PEN_DIR


@pytest.fixture(scope="module")
def task():
    from supermimic_mlx.dex.pen.task import PenTask
    from supermimic_mlx.dex.scene import build_model

    return PenTask(build_model("hand2-pen-spin"))


def _rotations(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q.T
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(n, 3, 3)  # fmt: skip


def _state(rng, n):
    R = _rotations(rng, n)
    x = np.concatenate((rng.uniform(-0.5, 0.5, (n, 20)), rng.normal(size=(n, 20)), rng.normal(0, 0.05, (n, 3)) + [0, 0.08, 0.05],
                        R.reshape(n, 9), rng.normal(size=(n, 3)), rng.normal(size=(n, 3))), -1)  # fmt: skip
    return mx.array(x.astype(np.float32))


def _ref(rng, n):
    return dict(q=mx.array(rng.uniform(-0.5, 0.5, (n, 20)).astype(np.float32)),
                p=mx.array(rng.normal(0, 0.05, (n, 3)).astype(np.float32)), R=mx.array(_rotations(rng, n).astype(np.float32)),
                links=mx.array(rng.normal(0, 0.05, (n, 21, 3)).astype(np.float32)))  # fmt: skip


def test_controller_is_residual_ema(task):
    rng = np.random.default_rng(0)
    n = 64
    a, c_prev, q_ref, bias = (rng.uniform(-2, 2, (n, 20)), rng.uniform(-0.6, 0.6, (n, 20)), rng.uniform(-1, 1, (n, 20)),
                              rng.uniform(-0.01, 0.01, (n, 20)))  # fmt: skip
    f = lambda v: mx.array(v.astype(np.float32))  # noqa: E731
    target, c = task.controller(f(a), f(c_prev), f(q_ref), f(bias))
    c_exp = 0.5 * np.clip(0.5 * a, -0.6, 0.6) + 0.5 * c_prev
    np.testing.assert_allclose(np.array(c), c_exp, atol=1e-6)
    np.testing.assert_allclose(np.array(target), q_ref + c_exp - bias, atol=1e-6)
    # a freeze holds the chosen joints at the last executed target; the EMA keeps updating underneath
    frozen, held = rng.random((n, 20)) < 0.3, rng.uniform(-1, 1, (n, 20))
    t2, c2 = task.controller(f(a), f(c_prev), f(q_ref), f(bias), frozen=mx.array(frozen), held=f(held))
    np.testing.assert_allclose(np.array(t2), np.where(frozen, held, q_ref + c_exp - bias), atol=1e-6)
    np.testing.assert_allclose(np.array(c2), c_exp, atol=1e-6)


@pytest.mark.skipif(not (PEN_DIR / "clips" / "03_continuous_multi_axis" / "index.json").exists(),
                    reason="the pen clips are missing: run tools/download_dex_assets.sh first")  # fmt: skip
def test_hold_freezes_reference():
    from supermimic_mlx.dex.pen.clips import ClipStore, load_recipe
    from supermimic_mlx.dex.pen.task import PenReference

    store = ClipStore(load_recipe("03"), assets.PEN_MOUNT_POS, assets.PEN_MOUNT_QUAT)
    ref = PenReference(store)
    clip = 2
    s, L = int(store.clip_start[clip]), int(store.clip_len[clip])
    time = np.array([-150, -7, -1, 0, 5, L - 1, L + 3])
    r = ref.lookup(mx.array(time), mx.full(time.shape, s), mx.full(time.shape, L))
    frame = np.array(r["frame"])
    assert frame.tolist() == [s, s, s, s, s + 5, s + L - 1, s + L - 1]
    held = time < 0
    for k in ("qd", "v", "w"):  # a held frame does not move, whatever velocity the clip starts with
        assert not np.array(r[k])[held].any(), k
    np.testing.assert_array_equal(np.array(r["q"]), store.qpos[frame])
    np.testing.assert_array_equal(np.array(r["qd"])[~held], store.qvel[frame][~held])
    np.testing.assert_array_equal(np.array(r["links"]), store.link_pos[frame])
    # the pen pose and velocities in the palm frame (the palm sits on the mount)
    w, x, y, z = np.array(assets.PEN_MOUNT_QUAT) / np.linalg.norm(assets.PEN_MOUNT_QUAT)
    Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip
    pen_palm = (store.pen_pos[frame] - np.array(assets.PEN_MOUNT_POS)) @ Rm
    np.testing.assert_allclose(np.array(r["p"]), pen_palm, atol=1e-6)
    np.testing.assert_allclose(np.array(r["v"])[~held], (store.pen_lin_vel[frame] @ Rm)[~held], atol=1e-5)
    np.testing.assert_allclose(np.array(r["w"])[~held], (store.pen_ang_vel[frame] @ Rm)[~held], atol=1e-4)


def test_obs_sizes(task):
    from supermimic_mlx.dex.pen.task import MEM_DIM, MEM_KEYS, flatten_memory, unflatten_memory

    rng = np.random.default_rng(1)
    n = 8
    x, ref, mem = _state(rng, n), _ref(rng, n), task.reset_memory(n)
    mem["bias"] = mx.array(rng.uniform(-0.01, 0.01, (n, 20)).astype(np.float32))
    mem["a1"] = mx.array(rng.uniform(-1, 1, (n, 20)).astype(np.float32))
    cam = mx.array(rng.normal(0, 0.05, (n, 6)).astype(np.float32))
    actor, critic = task.actor_obs(x, ref, mem, cam), task.critic_obs(x, ref, mem)
    assert actor.shape == (n, 155) and critic.shape == (n, 301)
    a, c = np.array(actor), np.array(critic)
    np.testing.assert_array_equal(a[:, :89], c[:, :89])  # the command: reference q, bounded axis points, links
    np.testing.assert_allclose(a[:, 89:109] - c[:, 89:109], np.array(mem["bias"]), atol=1e-6)  # the policy reads q + b
    np.testing.assert_array_equal(a[:, 129:135], np.array(cam))
    np.testing.assert_array_equal(a[:, 135:], c[:, 135:155])  # the last raw action
    # noise: U(+-0.015) on the joints, U(+-0.05) on the velocity before its 0.25 scale
    noisy = np.array(task.actor_obs(x, ref, mem, cam, key=mx.random.key(0)))
    assert 0 < np.abs(noisy[:, 89:109] - a[:, 89:109]).max() <= 0.015 + 1e-6
    assert 0 < np.abs(noisy[:, 109:129] - a[:, 109:129]).max() <= 0.25 * 0.05 + 1e-6
    flat = flatten_memory(mem)
    back = unflatten_memory(flat)
    assert list(back) == list(MEM_KEYS) and flat.shape == (n, MEM_DIM)
    for k in MEM_KEYS:
        np.testing.assert_array_equal(np.array(back[k]), np.array(mem[k]), err_msg=k)


def test_axis_points_ignore_roll(task):
    rng = np.random.default_rng(2)
    n = 32
    p = mx.array(rng.normal(0, 0.1, (n, 3)).astype(np.float32))
    R = _rotations(rng, n)
    th = rng.uniform(-math.pi, math.pi, n)
    c, s = np.cos(th), np.sin(th)
    one, zero = np.ones(n), np.zeros(n)
    roll = np.stack((one, zero, zero, zero, c, -s, zero, s, c), -1).reshape(n, 3, 3)  # about the shaft (body +X)
    R1, R2 = mx.array(R.astype(np.float32)), mx.array((R @ roll).astype(np.float32))
    for bounded in (False, True):
        a, b = np.array(task.axis_points(p, R1, bounded)), np.array(task.axis_points(p, R2, bounded))
        np.testing.assert_allclose(a, b, atol=1e-6)
    pts, shaft = np.array(task.axis_points(p, R1)), 0.1 * R[:, :, 0]
    np.testing.assert_allclose(pts, np.stack((np.array(p) + shaft, np.array(p) - shaft), 1), atol=1e-6)
    np.testing.assert_allclose(np.array(task.axis_points(p, R1, True)), 0.15 * np.tanh(pts / 0.15), atol=1e-6)


def test_overcurrent_charge_recursion(task):
    rng = np.random.default_rng(3)
    n, steps = 16, 200
    limits = rng.uniform(0.17, 0.67, (n, 20)).astype(np.float32)
    x, ref = _state(rng, n), _ref(rng, n)
    mem = task.reset_memory(n)
    charge = np.zeros((n, 20))
    zeros = mx.zeros((n, 20))
    for _ in range(steps):
        tau = rng.normal(0, 1.2 * limits).astype(np.float32)  # loads past the limit saturate at 1
        rho = np.minimum(np.abs(tau) / limits, 1.0)
        charge = np.clip(charge + 0.02 * (rho - charge / 2), 0, 1)
        _, parts = task.reward(x, x, ref, mem, zeros, mx.array(tau), mx.zeros((n, 15)), mx.array(limits), terms=True)
        np.testing.assert_allclose(np.array(parts["overcurrent"]) / task.dt, -4 * np.maximum(charge - 0.8, 0).sum(-1) / 0.2,
                                   atol=1e-4)  # fmt: skip
        mem = task.advance(mem, zeros, zeros, zeros, mx.array(tau), mx.array(limits))
        np.testing.assert_allclose(np.array(mem["charge"]), charge, atol=1e-5)
    assert (charge > 0.8).any()  # the penalty was exercised


def _runs(holding):
    """Lengths of the completed dropout runs of a (T, N) holding record."""
    out = []
    for col in holding.T:
        d = np.diff(np.concatenate(([0], col.astype(int), [0])))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        out += [e - s for s, e in zip(starts, ends) if e < len(col)]
    return np.array(out)


def _chain_stats(holding):
    prev, cur = holding[:-1], holding[1:]
    return cur[~prev].mean(), cur[prev].mean(), _runs(holding)


def test_camera_dropout_statistics():
    """1e5 ticks: dropout entry 0.03, continuation 0.78, runs of at most 40 ticks; a held frame repeats the last one
    shown, otherwise the frame measured one tick earlier (the 1-tick lag); the imagination emulation draws the same
    chain."""
    import dataclasses

    from supermimic_mlx.dex.pen.camera import CameraModel, emulate
    from supermimic_mlx.dex.pen.task import PenCfg

    rng = np.random.default_rng(4)
    n, steps = 100, 1000
    cam = CameraModel(n, np.random.default_rng(5))
    R = _rotations(rng, n).astype(np.float32)
    holding = np.zeros((steps, n), bool)
    for t in range(steps):
        p = rng.normal(0, 0.05, (n, 3)).astype(np.float32)  # a new pose every tick: frames are distinguishable
        raw_prev, obs_prev = cam.raw.copy(), cam.obs.copy()
        shown = cam.observe(p, R)
        holding[t] = cam.holding
        if t == 0:  # a just-reset world has no older frame: it shows the current measurement
            np.testing.assert_array_equal(shown, cam.raw)
        else:
            np.testing.assert_array_equal(shown, np.where(cam.holding[:, None], obs_prev, raw_prev))
    enter, cont, runs = _chain_stats(holding)
    assert abs(enter - 0.03) < 0.003 and abs(cont - 0.78) < 0.02 and runs.max() <= 40, (enter, cont, runs.max())
    # the cap: with certain continuation every run lasts exactly 40 ticks
    cam = CameraModel(n, np.random.default_rng(6), dataclasses.replace(PenCfg(), cam_dropout_continue=1.0))
    hold40 = np.zeros((steps, n), bool)
    for t in range(steps):
        cam.observe(rng.normal(0, 0.05, (n, 3)).astype(np.float32), R)
        hold40[t] = cam.holding
    assert set(_runs(hold40).tolist()) == {40}
    # the MLX emulation, from the simulator camera's memory
    mem = {k: mx.array(v) for k, v in cam.state().items()}
    mem.update(cam_hold=mx.zeros((n,)), cam_ticks=mx.zeros((n,)))
    key = mx.random.key(7)
    Rm = mx.array(R)
    emu = np.zeros((steps, n), bool)
    for t in range(steps):
        key, k = mx.random.split(key)
        raw_prev, obs_prev = np.array(mem["cam_raw"]), np.array(mem["cam_obs"])
        shown, mem = emulate(mem, mx.array(rng.normal(0, 0.05, (n, 3)).astype(np.float32)), Rm, k)
        emu[t] = np.array(mem["cam_hold"]) > 0.5
        np.testing.assert_array_equal(np.array(shown), np.where(emu[t][:, None], obs_prev, raw_prev))
    enter, cont, runs = _chain_stats(emu)
    assert abs(enter - 0.03) < 0.003 and abs(cont - 0.78) < 0.02 and runs.max() <= 40, (enter, cont, runs.max())


def test_camera_measurement_noise():
    """Per-episode bias (+-8 mm, +-0.05 rad) and per-tick jitter (+-2 mm, +-0.015 rad) of the measured pose, in both the
    simulator model and the emulation."""
    from supermimic_mlx.dex.pen.camera import CameraModel, emulate

    rng = np.random.default_rng(8)
    n = 2000
    cam = CameraModel(n, np.random.default_rng(9))
    p, R = np.zeros((n, 3), np.float32), _rotations(rng, n).astype(np.float32)
    assert np.abs(cam.bias_p).max() <= 0.008 and np.abs(cam.bias_p).max() > 0.007
    ang = np.arccos(np.clip((np.trace(cam.bias_R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    assert ang.max() <= 0.05 + 1e-5 and ang.max() > 0.045
    cam.observe(p, R)
    biased_shaft = (cam.bias_R @ R)[:, :, 0]
    mem = {k: mx.array(v) for k, v in cam.state().items()}
    _, mem = emulate(mem, mx.array(p), mx.array(R), mx.random.key(1))
    for raw in (cam.raw, np.array(mem["cam_raw"])):
        pts = 0.15 * np.arctanh(raw.reshape(n, 2, 3).astype(np.float64) / 0.15)  # undo the bound
        jitter_p = np.abs(pts.mean(1) - cam.bias_p)  # the true pen is at the origin
        assert jitter_p.max() <= 0.002 + 1e-5 and jitter_p.max() > 0.0015
        shaft = (pts[:, 0] - pts[:, 1]) / 0.2
        jitter_R = np.arccos(np.clip((shaft * biased_shaft).sum(-1) / np.linalg.norm(shaft, axis=-1), -1, 1))
        assert jitter_R.max() <= 0.015 + 1e-3 and jitter_R.max() > 0.01


def test_pd_torque_matches_mujoco(task):
    """The analytic actuator force (imagination's torque) equals MuJoCo's for the identified position actuators."""
    import mujoco

    from supermimic_mlx.dex.scene import build_model

    m = build_model("hand2-pen-spin")
    d = mujoco.MjData(m)
    rng = np.random.default_rng(10)
    lim = np.array(task.nominal_limits)
    for _ in range(5):
        d.qpos[task.qadr] = rng.uniform(-0.5, 0.5, 20)
        d.qvel[task.dadr] = rng.normal(0, 2, 20)
        d.ctrl[:] = d.qpos[task.qadr] + rng.normal(0, 0.2, 20)  # some forces saturate at the limits
        mujoco.mj_forward(m, d)
        x = mx.zeros((1, 58))
        x[:, :20], x[:, 20:40] = mx.array(d.qpos[task.qadr][None]), mx.array(d.qvel[task.dadr][None])
        one = mx.ones((1, 20))
        tau = np.array(task.pd_torque(x, mx.array(d.ctrl[None].astype(np.float32)), one, one, mx.array(lim[None])))[0]
        np.testing.assert_allclose(tau, d.actuator_force, atol=1e-5)


def test_unstable_flags(task):
    """numerical_instability: a non-finite state, the pen beyond 3 m or faster than 80 m/s, a joint faster than 80 rad/s."""
    qpos, qvel = np.zeros((5, 27)), np.zeros((5, 26))
    qpos[:, task.pen_qadr + 2], qpos[:, task.pen_qadr + 3] = 0.5, 1.0
    qvel[1, task.dadr[3]] = np.nan
    qpos[2, task.pen_qadr] = 3.1
    qvel[3, task.pen_dadr + 1] = -81.0
    qvel[4, task.dadr[7]] = 81.0
    assert task.unstable(qpos, qvel).tolist() == [False, True, True, True, True]
