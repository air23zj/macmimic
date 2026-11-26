"""The world model's and the termination head's input normalizers follow Dex-Supermimic's `fixed` variant (the config of
the released checkpoints): they are updated from the real transitions of the training worlds as they are collected
(the release's counts: 922 training worlds x 20064 steps = 18,499,008 for the world model and the head alike), never
from replay windows. Updating the head's normalizer from every replay window is upstream's `legacy` control arm: it
reaches the 2e8 cap within ~1,200 iterations and freezes the statistics of the early policy (a hold-progress spread
30x too small once the policy reaches goals).

The normalizer's features pair the recorded post-physics state x1 with the NEXT memory (the cage / controller / command
recursion on x1); the head's training "true" branch instead pairs x1 with the RECORDED memory and auxiliary state of
the same step (the pre-step ones) - both as in upstream's first commit (the released checkpoints) and HEAD.
`head_true_memory="next"` is the variant the first MacMimic runs used."""

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.learner import Learner, LearnerCfg, unflatten_aux, unflatten_memory
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import fields

N = 16
KEYS = ("x", "x1", "push", "u", "c", "action", "m", "aux", "contact")


def learner(env, window=1, **kw):
    return Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(16, 16, 16), wm_window=window, wm_batch=N, **kw))


@pytest.fixture(scope="module")
def setup():
    env = DexEnv(N, seed=4)
    buf = DexReplay(8, N, fields(N), seed=4)
    recs = []
    for i in range(6):
        rec, _ = env.step(mx.random.uniform(-1, 1, (N, 20), key=mx.random.key(i)))
        buf.add(rec)
        recs.append(rec)
    return env, buf, recs


def _window(env, *recs):
    T = len(recs)
    w = {k: mx.stack([mx.array(r[k]) for r in recs], 1) for k in KEYS}
    w["xi"], w["mask"] = mx.array(env.xi), mx.ones((N, T))
    w["terminated"], w["importance"] = mx.zeros((N, T)), mx.ones((N, T))
    return w


def _feats(L, env, rec, rows=slice(None)):
    a = {k: mx.array(rec[k][rows]) for k in ("x1", "m", "aux", "action", "c", "contact")}
    return L.true_features(a["x1"], a["m"], a["aux"], a["action"], a["c"], a["contact"], mx.array(env.xi[rows]))


def test_true_features_are_x1_and_its_context_under_the_next_memory(setup):
    env, _, recs = setup
    L, task, rec = learner(env), env.task, recs[-1]
    x1, act, tgt, xi = mx.array(rec["x1"]), mx.array(rec["action"]), mx.array(rec["c"]), mx.array(env.xi)
    mem, aux = unflatten_memory(mx.array(rec["m"])), unflatten_aux(mx.array(rec["aux"]))
    _, cage = task.reward(x1, mem, aux, act, mx.array(rec["contact"]), mx.ones((N, 20)), target=tgt)
    nxt = task.advance_controller(mem, act, tgt)
    nxt["cage"] = cage
    nxt = task.command_update(x1[:, 43:52].reshape(-1, 3, 3), nxt, mem["goal"])
    expected = mx.concatenate((x1, task.task_frame(x1, nxt, aux), xi), -1)
    np.testing.assert_allclose(np.array(_feats(L, env, rec)), np.array(expected), atol=1e-5)
    _, (_, true) = learner(env, head_true_memory="next")._wm_loss(_window(env, rec), None)  # the "next" variant's true branch
    np.testing.assert_allclose(np.array(true[:, 0]), np.array(expected), atol=1e-5)


def test_head_true_branch_pairs_x1_with_the_recorded_memory(setup):
    env, _, recs = setup
    L, task, xi = learner(env, window=2), env.task, mx.array(env.xi)
    _, (_, true) = L._wm_loss(_window(env, recs[-2], recs[-1]), None)
    for j, rec in enumerate(recs[-2:]):
        x1 = mx.array(rec["x1"])
        frame = task.task_frame(x1, unflatten_memory(mx.array(rec["m"])), unflatten_aux(mx.array(rec["aux"])))
        np.testing.assert_allclose(np.array(true[:, j]), np.array(mx.concatenate((x1, frame, xi), -1)), atol=1e-5)


def test_norms_update_from_the_training_worlds_as_collected(setup):
    env, buf, recs = setup
    L = learner(env)
    rows = buf.train_envs
    assert 0 < len(rows) < N
    for rec in recs:
        L.update_norms(*(mx.array(rec[k][rows]) for k in ("x", "x1", "u", "m", "aux", "action", "c", "contact")), mx.array(env.xi[rows]))
    n = len(recs) * len(rows)
    for norm in (L.wm.norm, L.wm.delta_norm, L.fail.norm):
        assert float(norm.count) == n
    feats = np.concatenate([np.array(_feats(L, env, rec, rows)) for rec in recs])
    np.testing.assert_allclose(np.array(L.fail.norm.mean), feats.mean(0), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.array(L.fail.norm.var), feats.var(0), rtol=1e-3, atol=1e-5)


def test_an_invalid_batch_leaves_the_norms_unchanged(setup):
    env, buf, recs = setup
    L = learner(env)
    rec = recs[-1]
    L.update_norms(*(mx.array(rec[k]) for k in ("x", "x1", "u", "m", "aux", "action", "c", "contact")), mx.array(env.xi), mx.array(False))
    for norm in (L.wm.norm, L.wm.delta_norm, L.fail.norm):
        assert float(norm.count) == 0


def test_a_world_model_update_leaves_the_head_normalizer_alone(setup):
    env, _, recs = setup
    L = learner(env)
    L.wm_update(_window(env, recs[-1]), 1e-4)
    assert float(L.fail.norm.count) == 0
