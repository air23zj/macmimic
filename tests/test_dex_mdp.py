"""The MLX reorient task model against MuJoCo: kinematics, tip velocities, cage, torque, contacts, the controller and
the goal state machine."""

import math
import os

import mlx.core as mx
import mujoco
import numpy as np
import pytest

from supermimic_mlx.dex import assets

pytestmark = pytest.mark.skipif(not (assets.WUJI_HAND2_DESCRIPTION_DIR / "mjcf" / "right.xml").exists(),
                                reason="run tools/download_dex_assets.sh first")  # fmt: skip


@pytest.fixture(scope="module")
def env():
    from supermimic_mlx.dex.mdp import ReorientTask
    from supermimic_mlx.dex.scene import build_model

    m = build_model()
    return m, ReorientTask(m)


def _random_state(m, task, rng):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("init_state").id)
    lo, hi = task.soft_lo_np, task.soft_hi_np
    d.qpos[task.qadr] = rng.uniform(lo, hi)
    d.qvel[task.dadr] = rng.normal(size=20)
    mujoco.mj_forward(m, d)
    return d


def test_tip_velocities_match_mujoco(env):
    m, task = env
    rng = np.random.default_rng(0)
    for _ in range(5):
        d = _random_state(m, task, rng)
        pid = m.body(task.palm_body).id
        q, qd = mx.array(d.qpos[task.qadr][None].astype(np.float32)), mx.array(d.qvel[task.dadr][None].astype(np.float32))
        x = mx.concatenate((q, qd, mx.zeros((1, 18))), -1)
        v = np.array(task.tip_velocities(task.fk(x)))[0] @ d.xmat[pid].reshape(3, 3).T  # palm -> world
        for i, s in enumerate(task.tip_sites):
            res = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, m.site(s).id, res, 0)  # world frame
            np.testing.assert_allclose(v[i], res[3:], atol=1e-4)


def test_cage_matches_mujoco_body_positions(env):
    m, task = env
    rng = np.random.default_rng(1)
    d = _random_state(m, task, rng)
    pid = m.body(task.palm_body).id
    pp, pR = d.xpos[pid], d.xmat[pid].reshape(3, 3)
    names = [n for n in task.kin.names]
    hand = np.array([pR.T @ (d.xpos[m.body(names[i]).id] - pp) for i in task.cage_idx])
    lo, hi = hand.min(0) - 0.01, hand.max(0) + 0.01
    hi[1] = hand[:, 1].max() + 0.03
    for offset in (np.zeros(3), np.array([0.0, 0.2, 0.0]), np.array([0.3, 0.0, 0.0])):
        cube = hand.mean(0) + offset
        ref = (np.maximum(lo - cube, 0) + np.maximum(cube - hi, 0)).sum()
        P = task.kin.forward(mx.array(d.qpos[task.qadr][None].astype(np.float32))).P
        got = float(task.cage_escape(P, mx.array(cube[None].astype(np.float32)))[0])
        assert abs(got - ref) < 1e-5, (offset, got, ref)


def test_pd_torque_matches_actuator_force(env):
    m, task = env
    rng = np.random.default_rng(2)
    d = _random_state(m, task, rng)
    d.ctrl[:] = rng.uniform(task.soft_lo_np, task.soft_hi_np)
    mujoco.mj_forward(m, d)
    x = np.zeros((1, 58), np.float32)
    x[0, :20], x[0, 20:40] = d.qpos[task.qadr], d.qvel[task.dadr]
    tau = np.array(task.pd_torque(mx.array(x), mx.array(d.ctrl[None].astype(np.float32)), 1.0, 1.0))[0]
    np.testing.assert_allclose(tau, d.actuator_force, atol=1e-5)


def test_controller_warmup_and_ema(env):
    _, task = env
    a = mx.full((1, 20), 0.6)
    c0 = task.default_q[None]
    held = task.controller(a, c0, mx.array([task.warmup_steps - 1.0]))
    np.testing.assert_allclose(np.array(held), np.array(c0))
    c = task.controller(a, c0, mx.array([float(task.warmup_steps)]))
    raw = np.clip(task.default_q_np + 0.6 * 0.5, task.soft_lo_np, task.soft_hi_np)
    al = task.cfg.ema_alpha
    np.testing.assert_allclose(np.array(c)[0], al * raw + (1 - al) * task.default_q_np, atol=1e-6)
    assert task.warmup_steps == math.ceil(0.4 / task.dt - 1e-9)


def test_command_state_machine(env):
    """Within the threshold for success_hold_steps -> success (count 1, window opens); goal_switch_delay window steps
    -> the goal switches (50 Hz variant: 13 and 50)."""
    _, task = env
    from supermimic_mlx.dex.mdp import random_rotations

    goal = mx.eye(3)[None]
    mem = task.reset_memory(1, goal)
    new_goal = random_rotations(1, mx.random.key(0))
    log = []
    hold, delay = task.cfg.success_hold_steps, task.cfg.goal_switch_delay
    for t in range(hold + delay + 5):
        mem = task.command_update(goal, mem, new_goal)  # the cube sits exactly on the goal
        log.append((float(mem["hold"][0]), float(mem["count"][0]), float(mem["in_window"][0]), float(mem["switched"][0])))
        if mem["switched"][0] > 0.5:
            break
    counts = [c for _, c, _, _ in log]
    assert counts.index(1.0) == hold - 1  # the hold-th update succeeds
    assert len(log) == hold + delay - 1 and log[-1][3] == 1.0  # window timer 1..delay from the success step on
    np.testing.assert_allclose(np.array(mem["goal"]), np.array(new_goal))


def test_contacts_from_sensors(env):
    m, task = env
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("init_state").id)
    for _ in range(50):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    c = task.contacts_from_sensors(d.sensordata[None])[0]
    assert c.shape == (32,)
    touching = {m.geom(d.contact[i].geom1).name for i in range(d.ncon)} | {m.geom(d.contact[i].geom2).name for i in range(d.ncon)}
    assert "object/cube" in touching
    assert c[:7].sum() >= 1  # the resting cube touches the palm or a finger


def test_integrate_difference_roundtrip(env):
    from supermimic_mlx.dex.mdp import difference, integrate, random_rotations

    rng = np.random.default_rng(3)
    R0, R1 = random_rotations(8, mx.random.key(1)), random_rotations(8, mx.random.key(2))
    a = mx.array(rng.normal(size=(8, 58)).astype(np.float32))
    b = mx.array(rng.normal(size=(8, 58)).astype(np.float32))
    a = mx.concatenate((a[:, :43], R0.reshape(8, 9), a[:, 52:]), -1)
    b = mx.concatenate((b[:, :43], R1.reshape(8, 9), b[:, 52:]), -1)
    np.testing.assert_allclose(np.array(integrate(a, difference(a, b))), np.array(b), atol=2e-5)


def test_fk_matches_mujoco(env):
    m, task = env
    rng = np.random.default_rng(4)
    for _ in range(5):
        d = _random_state(m, task, rng)
        pid = m.body(task.palm_body).id
        pp, pR = d.xpos[pid], d.xmat[pid].reshape(3, 3)
        fk = task.kin.forward(mx.array(d.qpos[task.qadr][None].astype(np.float32)))
        P, R = np.array(fk.P[0]), np.array(fk.R[0])
        for i, b in enumerate(task.kin.body_ids):
            np.testing.assert_allclose(pp + pR @ P[i], d.xpos[b], atol=2e-6)
            np.testing.assert_allclose(pR @ R[i], d.xmat[b].reshape(3, 3), atol=2e-6)


def test_fk_body_velocities_match_mujoco(env):
    """Every body's linear (at its origin) and angular velocity, the recursion the tip velocities build on."""
    m, task = env
    rng = np.random.default_rng(5)
    for _ in range(3):
        d = _random_state(m, task, rng)
        pR = d.xmat[m.body(task.palm_body).id].reshape(3, 3)
        q, qd = (mx.array(v[None].astype(np.float32)) for v in (d.qpos[task.qadr], d.qvel[task.dadr]))
        fk = task.kin.forward(q, qd)
        V, W = np.array(fk.V[0]) @ pR.T, np.array(fk.W[0]) @ pR.T  # palm -> world
        for i, b in enumerate(task.kin.body_ids):
            res = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, res, 0)  # world frame, at the body origin
            np.testing.assert_allclose(W[i], res[:3], atol=1e-4)
            np.testing.assert_allclose(V[i], res[3:], atol=1e-4)


def _rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return mx.array(np.array([[[1, 0, 0], [0, c, -s], [0, s, c]]], np.float32))


def _rot_x_mx(theta):
    c, s_ = mx.cos(theta), mx.sin(theta)
    z, o = mx.zeros_like(c), mx.ones_like(c)
    return mx.stack((o, z, z, z, c, -s_, z, s_, c), -1).reshape(theta.shape + (3, 3))


def test_soft_command_progresses_like_hard(env):
    """The soft update (upstream's relaxation, used only within a 32-step imagined rollout that starts from the
    replay's hard memory) does nothing far from the goal and makes the same progress as the hard one at the goal.
    Its success sigmoid leaks before the hold count reaches its threshold, so over many soft-only steps the window
    opens gradually rather than at once: compared by direction, not step by step."""
    _, task = env
    goal = mx.eye(3)[None]
    steps = task.cfg.success_hold_steps + task.cfg.goal_switch_delay
    far = task.reset_memory(1, goal)
    near_h, near_s = task.reset_memory(1, goal), task.reset_memory(1, goal)
    for _ in range(steps):
        far = task.command_update(_rot_x(1.0), far, goal, soft=True)
        near_h = task.command_update(_rot_x(0.0), near_h, goal)
        near_s = task.command_update(_rot_x(0.0), near_s, goal, soft=True)
    assert max(float(far[k][0]) for k in ("hold", "in_window", "count", "reward_hold_snapshot")) < 1e-3
    assert float(near_h["count"][0]) == 1.0 and float(near_s["count"][0]) > 0.5 and float(near_s["in_window"][0]) > 0.5


def test_soft_hold_escalation_has_a_gradient(env):
    """In a success window (opened by the hard update, as the replay's memory is), the soft step's hold bonus pulls
    the cube toward the goal; the hard step's is flat."""
    _, task = env
    goal = mx.eye(3)[None]
    mem = task.reset_memory(1, goal)
    for _ in range(task.cfg.success_hold_steps + 5):
        mem = task.command_update(_rot_x(0.05), mem, goal)
    assert float(mem["in_window"][0]) == 1.0

    def bonus(theta, soft):
        m = task.command_update(_rot_x_mx(theta), mem, goal, soft=soft)
        return (m["in_window"] * m["within"] * m["reward_hold_snapshot"]).sum()

    th = mx.array([0.19])
    assert float(mx.grad(lambda t: bonus(t, True))(th)[0]) < -1e-3  # turning away from the goal lowers the bonus
    assert float(mx.grad(lambda t: bonus(t, False))(th)[0]) == 0.0


def test_soft_cage_has_a_gradient(env):
    m, task = env
    from supermimic_mlx.dex.mdp import pack

    q = mx.array(task.default_q_np[None])
    P = task.kin.forward(q).P
    hand = np.array(P[0][task.cage_idx])
    out = mx.array((hand.max(0) + np.array([0.03, 0.0, 0.0]))[None].astype(np.float32))  # just outside on x
    g = mx.grad(lambda p: task.cage_outside(P, p, soft=True).sum())(out)
    assert float(mx.abs(g).sum()) > 1e-3
    assert float(task.cage_outside(P, out, soft=False)[0]) == 1.0


def test_cage_counter_is_the_rewards_counter(env):
    """cage_counter (positions only: what the termination head's features need) = reward()'s cage counter."""
    m, task = env
    rng = np.random.default_rng(6)
    n = 64
    q = rng.uniform(task.soft_lo_np, task.soft_hi_np, (n, 20))
    cube = rng.normal(0.0, 0.05, (n, 3)) + np.array(task.kin.forward(mx.array(q[:1].astype(np.float32))).P[0, task.cage_idx]).mean(0)
    x1 = np.zeros((n, 58), np.float32)
    x1[:, :20], x1[:, 20:40], x1[:, 40:43] = q, rng.normal(size=(n, 20)), cube
    x1[:, 43:52] = np.eye(3).reshape(-1)
    x1 = mx.array(x1)
    mem = task.reset_memory(n, mx.broadcast_to(mx.eye(3), (n, 3, 3)))
    mem["cage"] = mx.array(rng.integers(0, 30, n).astype(np.float32))
    aux = dict(palm_p=mx.zeros((n, 3)), palm_R=mx.broadcast_to(mx.eye(3), (n, 3, 3)), pert_dir=mx.zeros((n, 3)), pert_vel=mx.zeros((n, 1)),
               env_origin=mx.zeros((n, 3)), dr=mx.ones((n, 6)))  # fmt: skip
    a, contact, tau = mx.zeros((n, 20)), mx.zeros((n, 32)), mx.zeros((n, 20))
    P = task.kin.forward(x1[:, :20]).P
    for soft in (False, True):
        _, ref = task.reward(x1, mem, aux, a, contact, tau, soft=soft)
        got = task.cage_counter(x1, mem, P, soft=soft)
        np.testing.assert_array_equal(np.array(got), np.array(ref))
        assert 0 < float((np.array(ref) > np.array(mem["cage"])).mean()) < 1  # some worlds outside, some inside


def test_torque_penalty_is_the_raw_squared_torque(env):
    """Wuji's torque_penalty reads robot.data.actuator_effort_limit, which mjlab's entity data does not have: the
    term is -24 * sum(actuator_force^2), unnormalized (checked against upstream's per-term rewards to 4e-6)."""
    _, task = env
    from supermimic_mlx.dex.mdp import random_rotations

    rng = np.random.default_rng(5)
    n = 8
    x = np.zeros((n, 58), np.float32)
    x[:, :20] = task.default_q_np
    x[:, 43:52] = np.array(random_rotations(n, mx.random.key(3))).reshape(n, 9)
    mem = task.reset_memory(n, random_rotations(n, mx.random.key(4)))
    aux = dict(palm_p=mx.zeros((n, 3)), palm_R=mx.broadcast_to(mx.eye(3), (n, 3, 3)), pert_dir=mx.zeros((n, 3)), pert_vel=mx.zeros((n, 6)),
               env_origin=mx.zeros((n, 3)), dr=mx.ones((n, 6)))  # fmt: skip
    tau = rng.uniform(-1, 1, (n, 20)).astype(np.float32) * task.force_limit_np
    _, _, parts = task.reward(mx.array(x), mem, aux, mx.zeros((n, 20)), mx.zeros((n, 32)), mx.array(tau), terms=True)
    np.testing.assert_allclose(np.array(parts["torque"]) / task.dt, -24.0 * (tau**2).sum(-1), rtol=1e-5)
