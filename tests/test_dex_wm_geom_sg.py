"""Two cheaper world-model updates (default off: upstream's update).

`--wm_geom_sg`: world-model training sees the hand geometry of its predicted states (points and signed distances in the
cube's frame) without a gradient through the hand kinematics; the predicted state itself keeps its gradient through
the window. The loss is unchanged; only the backward through the kinematics goes (~15 % of a macmimic30 update).

`--head_every k`: the termination head trains on every k-th world-model batch only (its features are then never
computed on the others, ~18 % of an update); the world model's own update is the same either way."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from supermimic_mlx.dex.learner import Learner, LearnerCfg
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import parse
from supermimic_mlx.optim import flat, unflat

N = 16
KEYS = ("x", "x1", "push", "u", "c", "action", "m", "aux", "contact")


@pytest.fixture(scope="module")
def setup():
    env = DexEnv(N, seed=4)
    recs = []
    for i in range(6):
        rec, _ = env.step(mx.random.uniform(-1, 1, (N, 20), key=mx.random.key(i)))
        recs.append(rec)
    w = {k: mx.stack([mx.array(r[k]) for r in recs[-3:]], 1) for k in KEYS}
    w["xi"], w["mask"] = mx.array(env.xi), mx.ones((N, 3))
    w["terminated"], w["importance"] = mx.zeros((N, 3)), mx.ones((N, 3))
    return env, w


def learner(env, **kw):
    cfg = LearnerCfg(wm_hidden=(16, 16, 16), wm_window=3, wm_batch=N, wm_hand_geom=True, wm_hand_sdf=True, **kw)
    return Learner(env.task, env.xi.shape[1], cfg, seed=0)


def _grads(L, w):
    (loss, _), g = nn.value_and_grad(L.wm, L._wm_loss)(w, None)
    return loss, flat(g)


def test_geometry_stop_gradient_keeps_the_loss_and_changes_only_the_gradient(setup):
    env, w = setup
    a, b = learner(env), learner(env, wm_geom_sg=True)
    # a fresh model's last layer is zero (its output then ignores its inputs): perturb every weight
    a.wm.update(unflat({k: p + 0.1 * mx.random.normal(p.shape, key=mx.random.key(i))
                        for i, (k, p) in enumerate(flat(a.wm.trainable_parameters()).items())}))
    b.wm.update(a.wm.parameters())
    la, ga = _grads(a, w)
    lb, gb = _grads(b, w)
    np.testing.assert_allclose(float(lb), float(la), rtol=1e-6)
    diff = max(float(mx.abs(ga[k] - gb[k]).max()) for k in ga)
    assert diff > 0  # the window's later steps no longer backpropagate through the hand kinematics


def test_geometry_inputs_carry_no_gradient_to_the_state_with_the_flag(setup):
    env, w = setup
    L = learner(env)
    x, xi, u = w["x"][:, 0], w["xi"], w["u"][:, 0]
    from supermimic_mlx.dex.learner import unflatten_aux

    aux = unflatten_aux(w["aux"][:, 0])
    n_x = x.shape[-1]
    g_sg = mx.grad(lambda x: L.wm_inputs(x, xi, aux, u, geom_sg=True).sum())(x)
    g = mx.grad(lambda x: L.wm_inputs(x, xi, aux, u).sum())(x)
    np.testing.assert_allclose(np.array(g_sg), np.ones((N, n_x)), atol=0)  # only the state's own slot
    assert float(mx.abs(g - g_sg).max()) > 0
    np.testing.assert_array_equal(np.array(L.wm_inputs(x, xi, aux, u, geom_sg=True)), np.array(L.wm_inputs(x, xi, aux, u)))


def test_a_headless_update_moves_the_world_model_alike_and_leaves_the_head(setup):
    env, w = setup
    a, b = learner(env), learner(env)
    b.wm.update(a.wm.parameters()), b.fail.update(a.fail.parameters())
    fail0 = {k: np.array(p) for k, p in flat(b.fail.trainable_parameters()).items()}
    la, fa = a.wm_update(w, 1e-3)
    lb, fb = b.wm_update(w, 1e-3, head=False)
    mx.eval(a.state, b.state)
    np.testing.assert_allclose(float(lb), float(la), rtol=1e-6)
    assert np.isnan(float(fb)) and np.isfinite(float(fa))
    pa, pb = flat(a.wm.trainable_parameters()), flat(b.wm.trainable_parameters())
    for k in pa:
        np.testing.assert_allclose(np.array(pb[k]), np.array(pa[k]), atol=1e-6)
    fa1, fb1 = flat(a.fail.trainable_parameters()), flat(b.fail.trainable_parameters())
    for k in fail0:
        np.testing.assert_array_equal(np.array(fb1[k]), fail0[k])
    assert any(float(np.abs(np.array(fa1[k]) - fail0[k]).max()) > 0 for k in fail0)


def test_the_flags_default_to_upstream():
    args = parse(["--preset", "macmimic30"])
    assert args.wm_geom_sg is False and args.head_every == 1
    assert LearnerCfg().wm_geom_sg is False
