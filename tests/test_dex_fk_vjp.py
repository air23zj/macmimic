"""`kinematics.set_analytic_vjp(True)` (`--fk_grad analytic`): HandKinematics.forward computes its values in one Metal
kernel (the recursion's values to float rounding) and gets a closed-form gradient. For hinge chains,
d P_b / d q_j = z_j x (P_b - o_j) and d R_b / d q_j = [z_j]x R_b for every body b at or below joint j (z_j: the world
axis, o_j: the anchor); the velocity outputs add the second-order terms of a rigid subtree rotation. The VJP is then a masked sum over each joint's subtree (one small matmul) instead
of autodiff through the level-by-level recursion. It must equal autodiff to float rounding."""

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.dex import kinematics
from supermimic_mlx.dex.sim import DexEnv


@pytest.fixture(scope="module")
def kin():
    return DexEnv(4, seed=1).task.kin


def _grads(kin, q, qd, cot, analytic, compiled=False):
    kinematics.set_analytic_vjp(analytic)
    try:
        def f(q, qd):
            fk = kin.forward(q, qd)
            outs = (fk.P, fk.R) if qd is None else (fk.P, fk.R, fk.V, fk.W)
            return sum((o * c).sum() for o, c in zip(outs, cot))

        g = mx.grad(f, argnums=(0,) if qd is None else (0, 1))
        if compiled:
            g = mx.compile(g)
        out = g(q, qd)
        mx.eval(out)
        return out if isinstance(out, (tuple, list)) else (out,)
    finally:
        kinematics.set_analytic_vjp(False)


def _inputs(kin, lead, vel, seed):
    k = mx.random.split(mx.random.key(seed), 6)
    q = mx.random.uniform(-1.0, 1.0, lead + (kin.nj,), key=k[0])
    qd = mx.random.normal(lead + (kin.nj,), key=k[1]) * 3.0 if vel else None
    fk = kin.forward(q, qd)
    shapes = [fk.P.shape, fk.R.shape] + ([fk.V.shape, fk.W.shape] if vel else [])
    cot = [mx.random.normal(s, key=k[2 + i]) for i, s in enumerate(shapes)]
    return q, qd, cot


@pytest.mark.parametrize("vel", [False, True])
@pytest.mark.parametrize("lead", [(7,), (2, 3)])
def test_analytic_vjp_matches_autodiff(kin, vel, lead):
    q, qd, cot = _inputs(kin, lead, vel, seed=3 + len(lead) + 2 * vel)
    ref = _grads(kin, q, qd, cot, analytic=False)
    got = _grads(kin, q, qd, cot, analytic=True)
    for r, g in zip(ref, got):
        r, g = np.array(r), np.array(g)
        assert g.shape == r.shape
        np.testing.assert_allclose(g, r, rtol=2e-4, atol=2e-4 * np.abs(r).max())


def test_forward_values_unchanged_and_compiled(kin):
    q, qd, cot = _inputs(kin, (5,), True, seed=11)
    a = kin.forward(q, qd)
    kinematics.set_analytic_vjp(True)
    try:
        b = kin.forward(q, qd)
        for k in ("P", "R", "V", "W"):  # the Metal kernel's forward: the recursion's values to float rounding
            np.testing.assert_allclose(np.array(getattr(b, k)), np.array(getattr(a, k)), rtol=1e-5, atol=1e-5)
    finally:
        kinematics.set_analytic_vjp(False)
    ref = _grads(kin, q, qd, cot, analytic=False)
    got = _grads(kin, q, qd, cot, analytic=True, compiled=True)
    for r, g in zip(ref, got):
        np.testing.assert_allclose(np.array(g), np.array(r), rtol=2e-4, atol=2e-4 * np.abs(np.array(r)).max())


def test_off_by_default():
    assert kinematics.analytic_vjp() is False
