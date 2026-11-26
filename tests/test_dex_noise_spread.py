"""`--action_noise_spread s`: each training world explores with a fixed multiple of `--action_noise`, evenly spaced over
[1 - s, 1 + s] and shuffled over the worlds (Ape-X-style per-actor exploration levels; mean noise unchanged). Off by
default: one noise level for every world, the same draws as without the flag."""

import numpy as np

from supermimic_mlx.dex.train import noise_factors, parse


def test_no_spread_is_one_level():
    assert float(noise_factors(16, 0.0, 3)) == 1.0
    assert parse(["--preset", "macmimic30"]).action_noise_spread == 0.0


def test_spread_factors_are_even_shuffled_and_keep_the_mean():
    f = np.array(noise_factors(1024, 0.8, 0))[:, 0]
    assert f.shape == (1024,)
    np.testing.assert_allclose(np.sort(f), np.linspace(0.2, 1.8, 1024), atol=1e-6)
    assert abs(f.mean() - 1.0) < 1e-5
    assert not np.all(np.diff(f) > 0)  # shuffled: not ordered by world index (held-out worlds get every level)
    np.testing.assert_array_equal(f, np.array(noise_factors(1024, 0.8, 0))[:, 0])  # fixed per seed
