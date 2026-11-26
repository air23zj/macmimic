"""The termination head enters imagination once training switches it on (`Learner.use_fail` 0 -> 1 after the failure
warm-up). The policy update is compiled, and mx.compile turns arrays it reads but does not take as inputs into
constants of its first trace: the switch must reach the compiled update, not only the eager rollout."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.learner import Learner, LearnerCfg
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import fields


def _learner_and_starts(N=8):
    env = DexEnv(N, seed=5)
    buf = DexReplay(8, N, fields(N), seed=5)
    L = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(16, 16, 16), horizon=4), seed=0)
    for i in range(4):
        rec, _ = env.step(mx.random.uniform(-1, 1, (N, 20), key=mx.random.key(i)))
        buf.add(rec)
        a = {k: mx.array(rec[k]) for k in ("x", "x1", "u", "m", "aux", "action", "c", "contact")}
        L.update_norms(a["x"], a["x1"], a["u"], a["m"], a["aux"], a["action"], a["c"], a["contact"], mx.array(env.xi))
    s = buf.sample_starts(N, ["x", "m", "aux", "hist"])
    w = {k: mx.array(v) for k, v in s.items() if k != "env"}
    w["xi"], w["bias"] = mx.array(env.xi[s["env"]]), mx.array(env.bias[s["env"]])
    return L, w


def test_the_compiled_policy_update_sees_the_termination_switch():
    L, w = _learner_and_starts()
    key, zero = mx.random.key(3), mx.array(0.0)  # lr 0: the updates leave the actor as it is
    L.use_fail = mx.array(0.0)
    L._pi_c(w, zero, zero, key)  # the first trace happens before the switch, as in training
    _, (_, _, _, surv_off) = L._rollout(w, zero, key)
    L.use_fail = mx.array(1.0)
    _, (_, _, _, surv_on) = L._rollout(w, zero, key)
    assert float(surv_on) < float(surv_off) - 0.05, "a fresh head (p_fail at the 0.1 cap) must cut imagined survival"
    _, surv_c, _, _ = L._pi_c(w, zero, zero, key)
    np.testing.assert_allclose(float(surv_c), float(surv_on), rtol=1e-4)
