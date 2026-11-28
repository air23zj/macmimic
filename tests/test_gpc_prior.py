import math

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from supermimic_mlx import networks
from supermimic_mlx.gpc import prior as P
from supermimic_mlx.gpc.prior import CodePrior, ObsNorm, nucleus_sample

TINY = dict(obs_dim=7, d_model=32, ff=64, layers=3, heads=4)


def _tiny(dropout=0.1, **kw):
    mx.random.seed(0)
    return CodePrior(**{**TINY, **kw}, dropout=dropout)


def _data(b=5, seed=0):
    r = np.random.default_rng(seed)
    return mx.array(r.normal(size=(b, 7)).astype(np.float32)), mx.array(r.integers(0, 2401, (b, 4)).astype(np.int32))


def test_parameter_count_matches_super_gpc_at_93_channels():
    assert sum(v.size for _, v in tree_flatten(CodePrior(93).parameters())) == 43_859_297


def test_causal_mask_and_teacher_forcing():
    m = _tiny()
    obs, tok = _data()
    base = np.array(m.logits(obs, tok, train=False))
    for k in range(4):
        t2 = np.array(tok)
        t2[:, k] = (t2[:, k] + 1) % 2401
        new = np.array(m.logits(obs, mx.array(t2), train=False))
        assert np.array_equal(new[:, : k + 1], base[:, : k + 1])
        if k < 3:
            assert np.abs(new[:, k + 1 :] - base[:, k + 1 :]).max() > 1e-6
        else:
            assert np.array_equal(new, base)


def test_dropout_only_in_training():
    m = _tiny()
    obs, tok = _data()
    a, b = m.logits(obs, tok, train=False), m.logits(obs, tok, train=False)
    assert np.array_equal(np.array(a), np.array(b))
    assert np.abs(np.array(m.logits(obs, tok, train=True)) - np.array(a)).max() > 1e-4
    m0 = _tiny(dropout=0.0)
    assert np.allclose(np.array(m0.logits(obs, tok, train=True)), np.array(m0.logits(obs, tok, train=False)), atol=1e-6)


def test_layers_start_identical_and_positions_are_standard_normal():
    m = _tiny()
    p0 = dict(tree_flatten(m.layers[0].parameters()))
    for layer in m.layers[1:]:
        for name, v in tree_flatten(layer.parameters()):
            assert np.array_equal(np.array(v), np.array(p0[name]))
    pos = np.array(CodePrior(**TINY).pos)
    assert pos.shape == (1, 4, 32)
    big = np.array(CodePrior(7, 1024, 64, 1, 8).pos)  # 4096 values
    assert abs(big.std() - 1) < 0.05 and abs(big.mean()) < 0.1
    q = np.array(m.layers[0].q.weight)
    assert np.abs(q).max() <= math.sqrt(6 / (4 * 32)) + 1e-6 and not np.any(np.array(m.layers[0].q.bias))


def _np_ln(x, w, b):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b


def test_post_ln_layer_matches_a_numpy_reference():
    m = _tiny(dropout=0.0, layers=1)
    L = m.layers[0]
    # perturb everything (biases and LayerNorm included) so the reference is non-trivial
    r = np.random.default_rng(1)
    flat = tree_flatten(L.parameters())
    L.load_weights([(n, mx.array(np.array(v) + 0.1 * r.normal(size=v.shape).astype(np.float32))) for n, v in flat])
    x = r.normal(size=(3, 4, 32)).astype(np.float32)
    mask = np.triu(np.full((4, 4), -np.inf, np.float32), 1)
    out = np.array(L(mx.array(x), mx.array(mask), False))

    g = lambda mod: (np.array(mod.weight), np.array(mod.bias))  # noqa: E731

    def lin(mod, t):
        w, b = g(mod)
        return t @ w.T + b

    def heads(t):
        return t.reshape(3, 4, 4, 8).transpose(0, 2, 1, 3)

    q, k, v = heads(lin(L.q, x)), heads(lin(L.k, x)), heads(lin(L.v, x))
    s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(8) + mask
    s = np.exp(s - s.max(-1, keepdims=True))
    att = (s / s.sum(-1, keepdims=True)) @ v
    a = lin(L.out, att.transpose(0, 2, 1, 3).reshape(3, 4, 32))
    x1 = _np_ln(x + a, np.array(L.ln1.weight), np.array(L.ln1.bias))
    h = lin(L.ff1, x1)
    gelu = 0.5 * h * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
    ref = _np_ln(x1 + lin(L.ff2, gelu), np.array(L.ln2.weight), np.array(L.ln2.bias))
    assert np.abs(out - ref).max() < 1e-4


def _sample(probs, u, top_p):
    return int(nucleus_sample(mx.log(mx.array(np.array([probs], np.float32))), mx.array([u]), top_p)[0])


def test_nucleus_rule():
    # vocabulary of 2401 with a hand-made head: mass 0.5 at 10, 0.3 at 5, 0.2 split evenly with ties at 7 and 3
    probs = np.full(2401, 1e-12, np.float64)
    probs[[10, 5, 7, 3]] = [0.5, 0.3, 0.1, 0.1]
    probs /= probs.sum()
    # preceding mass in ranked order: 10 -> 0, 5 -> 0.5, 3 -> 0.8 (ties: 3 before 7), 7 -> 0.9, tail -> 1.0
    top_p = 0.85  # keeps 10, 5, 3; drops 7 and the tail
    kept = [3, 5, 10]  # CDF in vocabulary order: 3, 5, 10
    w = {3: 0.1, 5: 0.3, 10: 0.5}
    tot = sum(w.values())
    cdf = np.cumsum([w[i] for i in kept]) / tot
    for u in [0.0, cdf[0] - 1e-3, cdf[0] + 1e-3, cdf[1] - 1e-3, cdf[1] + 1e-3, 0.999999]:
        want = kept[min(int(np.sum(cdf <= u)), 2)]
        assert _sample(probs, u, top_p) == want
    # the top token is always kept, even with a tiny top_p
    assert _sample(probs, 0.5, 1e-9) == 10 and _sample(probs, 0.0, 1e-9) == 10
    # exact ties rank the lower index first: two equal tokens, top_p 0.4 keeps only the lower one
    tie = np.full(2401, 1e-12)
    tie[[100, 50]] = 0.5
    assert _sample(tie, 0.9, 0.4) == 50
    # temperature sharpens: at a very low temperature the argmax wins for any u
    lg = mx.log(mx.array(np.array([probs], np.float32)))
    assert int(nucleus_sample(lg, mx.array([0.99]), 1.0, 0.01)[0]) == 10


def test_generate_prefix_equals_full_recompute():
    m = _tiny(dropout=0.0)
    obs, _ = _data(b=6)
    u = mx.array(np.random.default_rng(3).uniform(size=(6, 4)).astype(np.float32))
    got = np.array(m.generate(obs, u))
    tokens = mx.zeros((6, 4), mx.int32)
    for k in range(4):
        lg = m.logits(obs, tokens, train=False)[:, k]
        tok = nucleus_sample(lg, u[:, k], 0.9, 1.0)
        tokens = mx.concatenate([tokens[:, :k], tok[:, None], tokens[:, k + 1 :]], axis=1)
    assert got.dtype == np.int32 and got.shape == (6, 4)
    assert np.array_equal(got, np.array(tokens))


def test_generation_ignores_process_precision():
    m = _tiny()
    obs, _ = _data(b=6)
    u = mx.array(np.random.default_rng(4).uniform(size=(6, 4)).astype(np.float32))
    ref = np.array(m.generate(obs, u))
    eval_ref = np.array(m.logits(obs, mx.array(ref), train=False))
    train_ref = np.array(_tiny(dropout=0.0).logits(obs, mx.array(ref), train=True))
    try:
        networks.set_compute_dtype(mx.bfloat16)
        P.set_bf16_linears(True)
        assert np.array_equal(np.array(m.generate(obs, u)), ref)
        assert np.array_equal(np.array(m.logits(obs, mx.array(ref), train=False)), eval_ref)
        # the switch does act in training
        t = np.array(_tiny(dropout=0.0).logits(obs, mx.array(ref), train=True))
    finally:
        networks.set_compute_dtype(None)
        P.set_bf16_linears(False)
    assert 0 < np.abs(t - train_ref).max() < 0.1


def test_obs_norm_ema_rule():
    n = ObsNorm(2)
    a = np.array([[1.0, 2.0], [3.0, 6.0]])
    b = np.array([[10.0, 0.0], [20.0, 4.0], [30.0, 8.0]])
    n.update(a)
    n.update(b)
    mean = 0.999 * (0.999 * 0 + 0.001 * a.mean(0)) + 0.001 * b.mean(0)
    var = 0.999 * (0.999 * 1 + 0.001 * a.var(0)) + 0.001 * b.var(0)
    assert n.mean.dtype == np.float64 and np.allclose(n.mean, mean, rtol=1e-12) and np.allclose(n.var, var, rtol=1e-12)
    x = mx.array([[1e6, -1e6], [0.0, 0.0]])
    y = np.array(n(x))
    assert y[0, 0] == 5 and y[0, 1] == -5
    assert np.allclose(y[1], (0 - mean) / np.sqrt(var + 1e-5), atol=1e-5)
    before = n.state()
    n(x)
    m = _tiny()
    m.logits(*_data(), train=False)
    m.generate(_data()[0], mx.zeros((5, 4)))
    assert m.obs_norm.updates == 0 and np.array_equal(m.obs_norm.mean, np.zeros(7))
    after = n.state()
    assert np.array_equal(before["mean"], after["mean"]) and before["updates"] == after["updates"] == 2
    n2 = ObsNorm(2)
    n2.load(before)
    assert np.array_equal(n2.mean, n.mean) and n2.updates == 2
    assert not any("mean" in k or "obs_norm" in k for k, _ in tree_flatten(m.parameters()))


def test_label_smoothed_loss_matches_formula():
    m = _tiny(dropout=0.0)
    obs, tok = _data(b=4)
    loss, (ce, acc) = m.loss(obs, tok, 0.01)
    s = np.array(m.logits(obs, tok, train=False)).astype(np.float64)
    lse = np.log(np.exp(s - s.max(-1, keepdims=True)).sum(-1)) + s.max(-1)
    t = np.take_along_axis(s, np.array(tok)[..., None], -1)[..., 0]
    assert abs(float(loss) - (lse - 0.99 * t - 0.01 * s.mean(-1)).mean()) < 1e-4
    assert abs(float(ce) - (lse - t).mean()) < 1e-4
    assert np.allclose(np.array(acc), (s.argmax(-1) == np.array(tok)).mean(0))


def test_compiled_logits_follow_obs_norm_updates():
    m = _tiny(dropout=0.0)
    obs, tok = _data()
    fn = mx.compile(lambda o, t: m.logits(o, t, train=False), inputs=[m.state, m.obs_norm.arrays])
    first = np.array(fn(obs, tok))
    r = np.random.default_rng(5)
    for _ in range(300):
        m.obs_norm.update(r.normal(3.0, 2.0, size=(64, 7)))
    eager = np.array(m.logits(obs, tok, train=False))
    assert np.abs(eager - first).max() > 1e-3
    assert np.allclose(np.array(fn(obs, tok)), eager, atol=1e-5)
    m.obs_norm.load({"mean": np.zeros(7), "var": np.ones(7), "updates": 0})
    assert np.allclose(np.array(fn(obs, tok)), first, atol=1e-5)


def test_obs_norm_update_refuses_the_wrong_width():
    n = ObsNorm(3)
    with pytest.raises(AssertionError, match="width 4.*3"):
        n.update(np.zeros((5, 4)))
    assert n.updates == 0
