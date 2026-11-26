"""`--wm_hand_vel`: the world model also gets each hand point's velocity relative to the cube (the cube's material point
under it), in the cube's body frame: the time derivative of learner.hand_in_cube. Contact friction depends on how a
finger slides against a face; from joint velocities the network would have to learn J(q) qd in the cube's rotating
frame. Off by default."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.learner import (Learner, LearnerCfg, cube_rotations, hand_in_cube, hand_points,
                                        hand_vel_in_cube, relabel_cube)
from supermimic_mlx.dex.sim import DexEnv


def _moving_states(env, n=4, seed=0):
    """Reset states with random joint velocities and cube velocities (a reset state is at rest)."""
    x = np.array(env.state(), np.float64)
    r = np.random.default_rng(seed)
    x[:, 20:40] = r.normal(0, 1.0, (n, 20))
    x[:, 52:55] = r.normal(0, 0.1, (n, 3))
    x[:, 55:58] = r.normal(0, 2.0, (n, 3))
    return x


def _rodrigues(w):
    th = np.linalg.norm(w)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _advance(x, h):
    """The state moved by h along its own velocities (q by qd, p by v, R by the palm-frame angular velocity w)."""
    y = x.copy()
    y[:, :20] += h * x[:, 20:40]
    y[:, 40:43] += h * x[:, 52:55]
    for b in range(len(x)):
        R = x[b, 43:52].reshape(3, 3)
        y[b, 43:52] = (_rodrigues(h * x[b, 55:58]) @ R).reshape(9)
    return y


def test_the_velocities_are_the_time_derivative_of_the_cube_frame_points():
    env = DexEnv(4, seed=1)
    x = _moving_states(env)
    h = 1e-3
    hp = np.array(hand_in_cube(env.task, mx.array(_advance(x, h).astype(np.float32))), np.float64)
    hm = np.array(hand_in_cube(env.task, mx.array(_advance(x, -h).astype(np.float32))), np.float64)
    want = (hp - hm) / (2 * h)
    got = np.array(hand_vel_in_cube(env.task, mx.array(x.astype(np.float32))))
    assert got.shape == want.shape == (4, 3 * hand_points(env.task))
    np.testing.assert_allclose(got, want, atol=2e-3 * np.abs(want).max())


def test_relabeling_the_cube_rotates_the_velocities():
    env = DexEnv(4, seed=1)
    x = mx.array(_moving_states(env).astype(np.float32))
    S = mx.array(cube_rotations()[[2, 6, 13, 21]])
    a = np.array(hand_vel_in_cube(env.task, x)).reshape(4, -1, 3)
    b = np.array(hand_vel_in_cube(env.task, relabel_cube(x, S))).reshape(4, -1, 3)
    np.testing.assert_allclose(b, np.einsum("bkj,bnk->bnj", np.array(S), a), atol=1e-5)


def test_the_flag_adds_the_velocities_and_a_given_fk_is_the_same():
    env = DexEnv(4, seed=1)
    x = mx.array(_moving_states(env).astype(np.float32))
    aux, xi, u = env.aux(), mx.array(env.xi), mx.zeros((4, 20))
    base = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8), wm_hand_geom=True), seed=0)
    on = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8), wm_hand_geom=True, wm_hand_vel=True), seed=0)
    k = 3 * hand_points(env.task)
    assert on.wm_in == base.wm_in + k
    a, b = base.wm_inputs(x, xi, aux, u), on.wm_inputs(x, xi, aux, u)
    np.testing.assert_allclose(np.array(b[..., -20 - k:-20]), np.array(hand_vel_in_cube(env.task, x)), atol=1e-6)
    np.testing.assert_allclose(np.array(b[..., :-20 - k]), np.array(a[..., :-20]), atol=0)
    # the rollout passes the state's kinematics with velocities (task.fk); positions-only kinematics are completed
    c = on.wm_inputs(x, xi, aux, u, fk=env.task.fk(x))
    d = on.wm_inputs(x, xi, aux, u, fk=env.task.kin.forward(x[..., :20]))
    np.testing.assert_allclose(np.array(c), np.array(b), atol=1e-6)
    np.testing.assert_allclose(np.array(d), np.array(b), atol=1e-6)
