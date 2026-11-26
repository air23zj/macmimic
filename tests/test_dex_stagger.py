"""`--stagger_starts`: the training worlds' first episodes end at a uniform 1..max steps instead of all at the full
length. Upstream starts every world together, so for the first ~1,000 iterations every world has the same age, the
replay holds no fresh-episode states after the first few hundred, and all worlds time out in one wave. Later
episodes keep the full length; off by default (and in evaluation)."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import parse


def test_default_limits_are_the_full_episode():
    env = DexEnv(8, seed=2)
    assert (env.limit == env.task.max_episode_length).all()
    assert parse(["--preset", "macmimic30"]).stagger_starts is False


def test_staggered_first_limits_spread_over_the_episode_and_keep_the_events_draws():
    a, b = DexEnv(64, seed=2), DexEnv(64, seed=2, stagger_starts=True)
    L = a.task.max_episode_length
    assert b.limit.min() >= 1 and b.limit.max() <= L and len(np.unique(b.limit)) > 32
    np.testing.assert_array_equal(b.xi, a.xi)  # the startup randomization is the same draw
    np.testing.assert_array_equal(b.state(), a.state())


def test_a_world_times_out_at_its_limit_and_then_gets_the_full_length():
    env = DexEnv(4, seed=2, stagger_starts=True)
    env.limit[:] = [3, 5, 10_000, 10_000]
    ended = {}
    for t in range(1, 7):
        rec, _ = env.step(mx.zeros((4, 20)))
        for i in np.nonzero(rec["done"])[0]:
            ended.setdefault(int(i), (t, bool(rec["terminated"][i])))
    assert ended[0] == (3, False) and ended[1] == (5, False)
    assert env.limit[0] == env.limit[1] == env.task.max_episode_length
    assert 2 not in ended and 3 not in ended
