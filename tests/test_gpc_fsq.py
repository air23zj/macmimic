import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx import networks
from supermimic_mlx.gpc.tokens import VOCAB, code_stats, codes_to_tokens, tokens_to_codes
from supermimic_mlx.networks import Policy, fsq, policy_from_args


def test_mlx_round_is_half_to_even():
    # fsq relies on it (super-gpc rounds like torch.round)
    x = mx.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5])
    assert np.array_equal(np.array(mx.round(x)), np.round(np.array(x)))


def test_fsq_codes_are_rounded_bounded_values():
    pre = mx.array(np.random.default_rng(0).normal(0, 2, 4096).astype(np.float32))
    latent, codes = fsq(pre)
    assert np.array_equal(np.array(codes), np.round(3 * np.tanh(np.array(pre))))
    assert np.allclose(np.array(latent), np.array(codes) / 3, atol=1e-6)
    assert np.array_equal(np.array(fsq(mx.array([50.0, -50.0]))[1]), [3.0, -3.0])


def test_fsq_gradient_is_straight_through():
    # d latent / d pre = d (tanh(pre)) / d pre = 1 - tanh(pre)^2
    pre = mx.array([0.3, -1.1, 2.0])
    g = mx.grad(lambda x: fsq(x)[0].sum())(pre)
    assert np.allclose(np.array(g), 1 - np.tanh(np.array(pre)) ** 2, atol=1e-6)


def test_tokens_round_trip_and_little_endian_order():
    codes = mx.array(np.random.default_rng(0).integers(-3, 4, size=(64, 16)).astype(np.float32))
    tok = codes_to_tokens(codes)
    assert tok.shape == (64, 4) and int(tok.max()) < VOCAB == 2401
    assert np.array_equal(np.array(tokens_to_codes(tok)), np.array(codes))
    one = mx.zeros((16,)) - 3
    one[1] = -2  # scalar 1 of group 0 contributes (code + 3) * 7**1 = 7
    assert np.array(codes_to_tokens(one)).tolist() == [7, 0, 0, 0]


def test_fsq_policy_encoder_stays_fp32_under_bf16():
    pi = Policy(93, 40, 29, fsq_half_levels=3, z_dim=16, enc_hidden=(64,), dec_hidden=(64,))
    g = mx.random.normal((32, 40))
    c32 = pi.codes(g)
    networks.set_compute_dtype(mx.bfloat16)
    try:
        assert np.array_equal(np.array(pi.codes(g)), np.array(c32))
    finally:
        networks.set_compute_dtype(None)


def test_fsq_policy_encode_and_fixed_dtype():
    pi = Policy(93, 40, 29, fsq_half_levels=3, z_dim=16, enc_hidden=(64,), dec_hidden=(64,))
    g = mx.random.normal((8, 40))
    assert pi.codes(g).shape == (8, 16)
    assert np.allclose(np.array(pi.encode(g)), np.array(pi.codes(g)) / 3, atol=1e-6)
    pi.fix_compute_dtype(mx.bfloat16)
    assert pi.enc.cdt is None and pi.dec.cdt == mx.bfloat16


def test_policy_from_args_parses_pi_fsq():
    base = {"hist": 10, "enc_hidden": "64", "dec_hidden": "64"}
    off = policy_from_args(base, 93, 40, 29)
    assert off.fsq_half_levels is None and off.dec.layers[0].weight.shape[1] == 32 + 93 * 10
    assert np.array(off.encode(mx.zeros((1, 40)))).shape == (1, 32)
    on = policy_from_args(base | {"pi_fsq": "16x7"}, 93, 40, 29)
    assert on.fsq_half_levels == 3 and on.dec.layers[0].weight.shape[1] == 16 + 93 * 10
    assert on.codes(mx.zeros((1, 40))).shape == (1, 16)
    with pytest.raises(ValueError, match="FSQ"):
        off.codes(mx.zeros((1, 40)))
    for bad in ("16x6", "abc", "16x5", "8x7", "16x9"):  # only the 16 x 7 packing of gpc/tokens.py is supported
        with pytest.raises(ValueError, match="16x7"):
            policy_from_args(base | {"pi_fsq": bad}, 93, 40, 29)


def test_code_stats_on_uniform_and_collapsed_codes():
    one = np.tile(np.array([1, -3, 2, 0] * 4, dtype=np.float32), (1000, 1))
    s = code_stats(one)
    assert s["tok_ppl"] == pytest.approx(1.0) and s["code_distinct"] == pytest.approx(1 / 1000)
    assert s["tok_entropy_ratio"] == pytest.approx(0.0, abs=1e-9) and s["extreme_frac"] == pytest.approx(0.25)
    rng = np.random.default_rng(0)
    u = rng.integers(-3, 4, size=(200_000, 16)).astype(np.float32)
    s = code_stats(u)
    assert s["tok_ppl"] > 0.9 * 2401 and s["tok_entropy_ratio"] > 0.9
    assert s["code_distinct"] > 0.99 and s["extreme_frac"] == pytest.approx(2 / 7, abs=0.01)


def test_code_stats_levels_and_per_token_perplexity():
    rng = np.random.default_rng(1)
    u = rng.integers(-3, 4, size=(50_000, 16)).astype(np.float32)
    s = code_stats(u)
    assert s["levels_used"] == 7.0 and s["level_entropy_ratio"] > 0.99
    assert len(s["tok_ppl_each"]) == 4 and s["tok_ppl_min"] == min(s["tok_ppl_each"])
    assert s["tok_ppl"] == pytest.approx(np.mean(s["tok_ppl_each"]))
    c = u.copy()
    c[:, 5] = 2.0  # one scalar collapsed: 1 of the 7 levels used by it
    s = code_stats(c)
    assert s["levels_used"] == pytest.approx((15 * 7 + 1) / 16)
    assert s["level_entropy_ratio"] == pytest.approx(15 / 16, abs=0.01)
    t = u.copy()
    t[:, 8:12] = 0.0  # token 2 collapsed, the others uniform
    s = code_stats(t)
    assert s["tok_ppl_min"] == pytest.approx(1.0) and s["tok_ppl_each"][2] == pytest.approx(1.0)
    assert s["tok_ppl"] > 0.7 * 2401 and s["levels_used"] == pytest.approx((12 * 7 + 4) / 16)
