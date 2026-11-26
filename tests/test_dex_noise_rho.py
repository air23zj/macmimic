"""`--action_noise_rho r`: the collection noise as an AR(1) process per world and joint (stationary std 1, lag-1
correlation r). The targets' EMA filter averages white noise at 50 Hz away; correlated noise moves the fingers. Off
by default: white noise, the same draws as without the flag."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.train import ar1_noise, parse


def test_rho_zero_is_the_plain_normal_draw():
    mx.random.seed(5)
    ref = np.array(mx.random.normal((8, 20)))
    mx.random.seed(5)
    np.testing.assert_array_equal(np.array(ar1_noise(None, 0.0, (8, 20))), ref)
    mx.random.seed(5)
    np.testing.assert_array_equal(np.array(ar1_noise(mx.ones((8, 20)), 0.0, (8, 20))), ref)
    assert parse(["--preset", "macmimic30"]).action_noise_rho == 0.0


def test_ar1_keeps_unit_std_and_has_the_lag_one_correlation():
    mx.random.seed(0)
    e, xs = None, []
    for _ in range(400):
        e = ar1_noise(e, 0.8, (256, 20))
        xs.append(np.array(e))
    x = np.stack(xs)  # (T, 256, 20)
    assert abs(x.std() - 1.0) < 0.03
    c1 = (x[1:] * x[:-1]).mean() / x.var()
    c3 = (x[3:] * x[:-3]).mean() / x.var()
    assert abs(c1 - 0.8) < 0.02 and abs(c3 - 0.512) < 0.03
