"""`--wm_hand_sdf`: the world model also gets each hand point's signed distance to the cube's box (from its
cube-frame coordinates, learner.hand_in_cube): contact is a non-smooth function of those coordinates (the nearest face
changes across the box's diagonals) that the network would otherwise have to learn. Off by default."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.learner import Learner, LearnerCfg, box_sdf, cube_rotations, hand_in_cube, hand_points, relabel_cube
from supermimic_mlx.dex.sim import DexEnv


def test_the_cube_box_is_read_from_the_model():
    env = DexEnv(1, seed=0)
    np.testing.assert_allclose(np.array(env.task.cube_half), [0.027] * 3, atol=1e-7)


def test_box_signed_distance():
    h = mx.array([0.027] * 3)
    pts = mx.array([[0.0, 0, 0], [0.037, 0, 0], [0.030, 0.031, 0], [0.022, 0, 0], [0.0, -0.020, 0.025]])
    want = [-0.027, 0.010, np.hypot(0.003, 0.004), -0.005, -0.002]
    np.testing.assert_allclose(np.array(box_sdf(pts, h)), want, atol=1e-6)
    g = mx.grad(lambda p: box_sdf(p, h).sum())(pts)
    assert np.isfinite(np.array(g)).all()


def test_the_flag_adds_one_distance_per_point_invariant_under_the_symmetry():
    env = DexEnv(4, seed=1)
    x, aux, xi, u = mx.array(env.state()), env.aux(), mx.array(env.xi), mx.zeros((4, 20))
    base = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8), wm_hand_geom=True), seed=0)
    on = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8), wm_hand_geom=True, wm_hand_sdf=True), seed=0)
    n = hand_points(env.task)
    assert on.wm_in == base.wm_in + n
    a, b = base.wm_inputs(x, xi, aux, u), on.wm_inputs(x, xi, aux, u)
    local = hand_in_cube(env.task, x).reshape(4, n, 3)
    np.testing.assert_allclose(np.array(b[..., -20 - n:-20]), np.array(box_sdf(local, env.task.cube_half)), atol=1e-6)
    np.testing.assert_allclose(np.array(b[..., :-20 - n]), np.array(a[..., :-20]), atol=0)
    S = mx.array(cube_rotations()[[1, 5, 9, 17]])
    c = on.wm_inputs(relabel_cube(x, S), xi, aux, u)
    np.testing.assert_allclose(np.array(c[..., -20 - n:-20]), np.array(b[..., -20 - n:-20]), atol=1e-6)
