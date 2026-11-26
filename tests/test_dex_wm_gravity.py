"""`--wm_gravity`: the world model also gets gravity in the palm frame. The hand's mount is pitched per episode
(U(-0.4, 0.1) rad about the world Y axis), so a world model fed palm-frame states alone (Dex-Supermimic's inputs) cannot
tell which way the cube falls or slides; the critic's and the termination head's contexts already carry the palm
orientation. Off by default (upstream's inputs)."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.learner import Learner, LearnerCfg, gravity_in_palm, unflatten_aux
from supermimic_mlx.dex.sim import DexEnv


def test_gravity_in_the_palm_frame():
    a = 0.3  # a pitch about the world Y axis
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)  # palm -> world
    g = np.array(gravity_in_palm({"palm_R": mx.array(R[None])}))[0]
    np.testing.assert_allclose(g, R.T @ np.array([0, 0, -1.0]), atol=1e-6)


def test_the_flag_adds_three_inputs_and_off_keeps_upstreams():
    env = DexEnv(4, seed=1)
    x = mx.array(env.state())
    aux = env.aux()
    u = mx.zeros((4, 20))
    xi = mx.array(env.xi)
    off = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8)), seed=0)
    on = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8), wm_gravity=True), seed=0)
    assert on.wm_in == off.wm_in + 3
    a, b = off.wm_inputs(x, xi, aux, u), on.wm_inputs(x, xi, aux, u)
    assert a.shape[-1] == off.wm_in and b.shape[-1] == on.wm_in
    np.testing.assert_allclose(np.array(b[..., -23:-20]), np.array(gravity_in_palm(aux)), atol=1e-6)
    np.testing.assert_allclose(np.array(b[..., :-23]), np.array(a[..., :-20]), atol=0)
    x1, _ = on.wm(x, b)  # the world model takes the wider input
    assert x1.shape == x.shape
