"""The hand networks train only their weights: normalizer statistics and the world model's error floor are constants
(Dex-Supermimic registers the error floor as a buffer). A trainable floor lets the optimizer raise it until the state
loss ignores a dimension (it reached 6 m for the cube position in a run)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from supermimic_mlx.dex.mdp import difference
from supermimic_mlx.dex.networks import ERROR_FLOOR, Actor, Critic, FailureHead, WorldModel
from supermimic_mlx.optim import MuonAdam, flat, unflat


def _non_weights(module):
    return [k for k, _ in tree_flatten(module.trainable_parameters()) if not k.startswith("net.")]


def test_only_weights_are_trainable():
    for m in (WorldModel(30, 4, (16, 16)), Actor(12, 3), FailureHead(10), Critic(12)):
        assert _non_weights(m) == [], type(m).__name__


def test_world_model_update_keeps_the_error_floor():
    mx.random.seed(0)
    wm = WorldModel(30, 4, (16, 16))
    wm.delta_norm.var = mx.full(wm.delta_norm.var.shape, 1e-12)  # state changes smaller than the floor: the floor binds
    x = mx.random.normal((64, 58)) * 0.01
    inp = mx.random.normal((64, 30))
    target = x + 0.001 * mx.random.normal((64, 58))

    def loss(model):
        x1, _ = model(x, inp)
        return (difference(x1, target) / model.error_std()).square().mean()

    opt = MuonAdam(flat(wm.trainable_parameters()), ())
    for _ in range(20):
        _, g = nn.value_and_grad(wm, loss)(wm)
        wm.update(unflat(opt.step(flat(wm.trainable_parameters()), flat(g), 1e-2)))
    np.testing.assert_array_equal(np.array(wm.error_floor), np.array(ERROR_FLOOR, np.float32))


def test_row_grad_clip_bounds_each_rows_gradient():
    """learner.row_grad_clip: identity forward; backward, each row's gradient is clipped to k x the median row norm."""
    import mlx.core as mx
    import numpy as np

    from supermimic_mlx.dex.learner import row_grad_clip

    f = row_grad_clip(2.0)
    x = mx.array(np.arange(12, dtype=np.float32).reshape(4, 3))
    scale = mx.array([[1.0], [2.0], [3.0], [100.0]])
    g = mx.grad(lambda v: (f(v) * scale).sum())(x)
    np.testing.assert_array_equal(np.array(f(x)), np.array(x))
    norms = np.linalg.norm(np.array(g), axis=1)  # rows of ones times 1, 2, 3, 100: norms sqrt(3) x (1, 2, 3, 100)
    np.testing.assert_allclose(norms, np.sqrt(3) * np.array([1.0, 2.0, 3.0, 2 * 3.0]), rtol=1e-6)  # median (sorted [1,2,3,100])[2] = 3


def test_mixed_precision_layout_runs_the_actor_and_head_in_fp32():
    """--precision mixed: with the global compute dtype bf16, an MLP with cdt None computes in fp32, a "global" one in bf16."""
    from types import SimpleNamespace

    from supermimic_mlx import networks
    from supermimic_mlx.dex.train import apply_precision

    mx.random.seed(0)
    L = SimpleNamespace(actor=Actor(12, 3), fail=FailureHead(10), wm=WorldModel(30, 4, (16, 16)), critic=Critic(12))
    ema = Actor(12, 3)
    x = mx.random.normal((8, 12))
    old = networks.COMPUTE_DTYPE
    try:
        apply_precision(SimpleNamespace(precision="mixed"), L, ema)
        assert networks.COMPUTE_DTYPE == mx.bfloat16
        assert L.actor.net.cdt is None and ema.net.cdt is None and L.fail.net.cdt is None
        assert L.wm.net.cdt == "global" and L.critic.net.cdt == "global"
        fp32 = np.array(L.actor.net(x))
        L.actor.net.cdt = mx.float32
        np.testing.assert_allclose(fp32, np.array(L.actor.net(x)), rtol=1e-5, atol=1e-6)
        L.actor.net.cdt = "global"
        assert not np.allclose(fp32, np.array(L.actor.net(x)), rtol=1e-6, atol=1e-8)  # the global one ran bf16
    finally:
        networks.set_compute_dtype(old)


def test_other_precisions_leave_every_mlp_global():
    from types import SimpleNamespace

    from supermimic_mlx.dex.train import apply_precision

    L = SimpleNamespace(actor=Actor(12, 3), fail=FailureHead(10), wm=WorldModel(30, 4, (16, 16)), critic=Critic(12))
    apply_precision(SimpleNamespace(precision="fp32"), L)
    assert all(m.net.cdt == "global" for m in (L.actor, L.fail, L.wm, L.critic))


def test_world_model_layouts():
    """The sizes are parameters (DexGO's world model and head) and the defaults are dex.mdp's: a world model with a
    64-value state change (reward.integrate) returns (B, 76) states and 26 contact logits and starts at integrate(x, 0);
    FailureHead(262, state_dim=68) takes 330 inputs; kin_prior (the kinematic integral of dex.mdp's 52-value change)
    with another state change raises, and so does an error floor of the wrong size."""
    import pytest

    from supermimic_mlx import nprot
    from supermimic_mlx.dex import mdp
    from supermimic_mlx.dex.dexgo import reward as R
    from supermimic_mlx.dex.dexgo.learner import ERROR_FLOOR as DEXGO_FLOOR
    from supermimic_mlx.dex.dexgo.learner import HEAD_STATE_DIM

    mx.random.seed(0)
    rng = np.random.default_rng(0)
    B = 8

    def rot():
        q = rng.normal(size=(B, 4))
        return nprot.quat_to_mat(q / np.linalg.norm(q, axis=-1, keepdims=True)).reshape(B, 9)

    x = np.concatenate((rng.normal(size=(B, 40)), 0.05 * rng.normal(size=(B, 3)), rot(), rng.normal(size=(B, 6)),
                        rng.normal(size=(B, 3)), rot(), rng.normal(size=(B, 6))), -1)  # fmt: skip
    x = mx.array(x.astype(np.float32))
    wm = WorldModel(168, 26, (16, 16), delta_dim=64, error_floor=DEXGO_FLOOR, integrate_fn=R.integrate)
    x1, logit = wm(x, mx.array(rng.normal(size=(B, 168)).astype(np.float32)))
    assert x1.shape == (B, 76) and logit.shape == (B, 26)
    np.testing.assert_allclose(np.array(x1), np.array(R.integrate(x, mx.zeros((B, 64)))), atol=1e-6)
    assert wm.delta_norm.mean.shape == (64,) and wm.error_std().shape == (64,)
    np.testing.assert_array_equal(np.array(wm.error_floor), DEXGO_FLOOR)
    assert _non_weights(wm) == []
    assert HEAD_STATE_DIM == 68
    head = FailureHead(262, state_dim=HEAD_STATE_DIM)
    assert head.norm.mean.shape == (330,) and head.net.layers[0].weight.shape == (256, 330)
    assert head(mx.zeros((B, 330))).shape == (B,)
    with pytest.raises(ValueError, match="kin_prior"):
        WorldModel(168, 26, (16, 16), (0.05, 6), delta_dim=64, error_floor=DEXGO_FLOOR, integrate_fn=R.integrate)
    with pytest.raises(ValueError, match="kin_prior"):
        WorldModel(30, 4, (16, 16), (0.05, 6), integrate_fn=R.integrate)
    with pytest.raises(ValueError, match="error_floor"):
        WorldModel(168, 26, (16, 16), delta_dim=64)  # dex.mdp's 52 floors for a 64-value change
    # the defaults: dex.mdp's 58-value state and 52-value change, as every existing task's
    wm0 = WorldModel(30, 4, (16, 16))
    assert wm0.delta_dim == 52 and wm0.integrate_fn is mdp.integrate and wm0.net.layers[-1].weight.shape[0] == 56
    np.testing.assert_array_equal(np.array(wm0.error_floor), ERROR_FLOOR)
    assert FailureHead(10).norm.mean.shape == (68,)
