"""The actor's objective. Upstream (`pi_lam` 1): the horizon's discounted return plus the discounted end value,
gated by imagined survival. `pi_lam` < 1: the lambda-return the critic is trained toward, so the actor's gradient also
flows through the critic's value at every imagined step."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.learner import Learner, LearnerCfg, lambda_return
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import fields

H, B, GAMMA = 6, 5, 0.97


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    rs = [mx.array(rng.normal(size=B).astype(np.float32)) for _ in range(H)]
    conts = [mx.array(rng.uniform(0.5, 1.0, size=B).astype(np.float32)) for _ in range(H)]
    values = mx.array(rng.normal(size=(H, B)).astype(np.float32))  # V(s_1) .. V(s_H)
    return rs, conts, values


def test_lambda_one_is_the_horizon_return_plus_the_end_value():
    rs, conts, values = _inputs()
    surv, ref = np.ones(B), np.zeros(B)
    for t in range(H):
        ref += GAMMA**t * surv * np.array(rs[t])
        surv = surv * np.array(conts[t])
    ref += GAMMA**H * surv * np.array(values[-1])
    np.testing.assert_allclose(np.array(lambda_return(rs, conts, values, GAMMA, 1.0)), ref, rtol=1e-5)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95])
def test_lambda_return_matches_its_closed_form(lam):
    """G_0 = sum_t (g l)^t S_t r_t + sum_{t < H-1} (g l)^t g (1 - l) S_{t+1} V_{t+1} + (g l)^(H-1) g S_H V_H, with S_t
    the survival before step t."""
    rs, conts, values = _inputs(1)
    r, c, v = np.array(rs), np.array(conts), np.array(values)
    S = np.concatenate([np.ones((1, B)), np.cumprod(c, 0)])  # S_0 .. S_H
    d = GAMMA * lam
    ref = sum(d**t * S[t] * r[t] for t in range(H))
    ref += sum(d**t * GAMMA * (1 - lam) * S[t + 1] * v[t] for t in range(H - 1))
    ref += d ** (H - 1) * GAMMA * S[H] * v[H - 1]
    np.testing.assert_allclose(np.array(lambda_return(rs, conts, values, GAMMA, lam)), ref, rtol=1e-5, atol=1e-6)


def test_rollout_with_the_lambda_objective_gives_a_finite_actor_gradient():
    import mlx.nn as nn

    N = 8
    env = DexEnv(N, seed=5)
    buf = DexReplay(8, N, fields(N), seed=5)
    recs = []
    for i in range(4):
        rec, _ = env.step(mx.random.uniform(-1, 1, (N, 20), key=mx.random.key(i)))
        buf.add(rec)
        recs.append(rec)
    s = buf.sample_starts(N, ["x", "m", "aux", "hist"])
    w = {k: mx.array(v) for k, v in s.items() if k != "env"}
    w["xi"], w["bias"] = mx.array(env.xi[s["env"]]), mx.array(env.bias[s["env"]])
    losses = {}
    for lam in (1.0, 0.9):
        L = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(16, 16, 16), horizon=4, pi_lam=lam), seed=0)
        L.use_fail = mx.array(1.0)
        for r in recs:  # as in training: the normalizers see collected transitions before any update (empty ones give NaN)
            a = {k: mx.array(r[k]) for k in ("x", "x1", "u", "m", "aux", "action", "c", "contact")}
            L.update_norms(a["x"], a["x1"], a["u"], a["m"], a["aux"], a["action"], a["c"], a["contact"], mx.array(env.xi))
        (loss, _), g = nn.value_and_grad(L.actor, L._rollout)(w, mx.array(0.0), mx.random.key(7))
        gn = float(mx.sqrt(sum((x * x).sum() for _, x in tree_flatten(g))))
        assert np.isfinite(float(loss)) and np.isfinite(gn) and gn > 0
        losses[lam] = float(loss)
    assert losses[1.0] != losses[0.9]
