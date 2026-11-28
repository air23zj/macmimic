"""`--pi_lr_end_mult` (with --pi_lr_decay_from / --pi_lr_decay_to): the ACTOR's step size alone falls linearly from
--pi_lr_mult to the end multiplier over the given iterations (the world model, head and critic keep theirs: an
all-step-size decay hurt, the world model being the bottleneck)."""

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.learner import Learner, LearnerCfg
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import fields, parse, pi_lr_scale


def test_the_schedule_is_flat_then_linear_then_flat():
    a = parse(["--pi_lr_mult", "4", "--pi_lr_end_mult", "1", "--pi_lr_decay_from", "100", "--pi_lr_decay_to", "300"])
    assert pi_lr_scale(0, a) == 1.0 and pi_lr_scale(100, a) == 1.0
    np.testing.assert_allclose(pi_lr_scale(200, a), (4 + 1) / 2 / 4)
    assert pi_lr_scale(300, a) == 0.25 and pi_lr_scale(10_000, a) == 0.25
    assert pi_lr_scale(200, parse([])) == 1.0  # off by default


def test_a_zero_actor_scale_leaves_the_actor_and_still_fits_the_critic():
    N = 8
    env = DexEnv(N, seed=5)
    buf = DexReplay(8, N, fields(N), seed=5)
    L = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(16, 16, 16), horizon=4, critic_epochs=1, critic_minibatches=2), seed=0)
    for i in range(4):
        rec, _ = env.step(mx.random.uniform(-1, 1, (N, 20), key=mx.random.key(i)))
        buf.add(rec)
        a = {k: mx.array(rec[k]) for k in ("x", "x1", "u", "m", "aux", "action", "c", "contact")}
        L.update_norms(a["x"], a["x1"], a["u"], a["m"], a["aux"], a["action"], a["c"], a["contact"], mx.array(env.xi))
    s = buf.sample_starts(N, ["x", "m", "aux", "hist"])
    w = {k: mx.array(v) for k, v in s.items() if k != "env"}
    w["xi"], w["bias"] = mx.array(env.xi[s["env"]]), mx.array(env.bias[s["env"]])
    pi0 = {k: np.array(v) for k, v in tree_flatten(L.actor.trainable_parameters())}
    v0 = {k: np.array(v) for k, v in tree_flatten(L.critic.trainable_parameters())}
    L.policy_update(w, 1e-3, 0.0, np.random.default_rng(0), pi_scale=0.0)
    mx.eval(L.state)
    assert all(np.array_equal(np.array(v), pi0[k]) for k, v in tree_flatten(L.actor.trainable_parameters()))
    assert any(not np.array_equal(np.array(v), v0[k]) for k, v in tree_flatten(L.critic.trainable_parameters()))


def test_the_collection_noise_schedule():
    from supermimic_mlx.dex.train import action_noise_at

    a = parse(["--action_noise", "0.5", "--action_noise_end", "0.1", "--action_noise_decay_to", "1000"])
    assert action_noise_at(0, a) == 0.5
    np.testing.assert_allclose(action_noise_at(500, a), 0.3)
    assert action_noise_at(1000, a) == 0.1 and action_noise_at(5000, a) == 0.1
    assert action_noise_at(700, parse(["--action_noise", "0.5"])) == 0.5  # off by default


def test_action_noise_decay_from_starts_the_fall_late():
    from supermimic_mlx.dex.train import action_noise_at

    a = parse(["--action_noise", "0.5", "--action_noise_end", "0.1", "--action_noise_decay_from", "8000",
               "--action_noise_decay_to", "12000"])
    assert action_noise_at(0, a) == 0.5 and action_noise_at(8000, a) == 0.5
    np.testing.assert_allclose(action_noise_at(10000, a), 0.3)
    assert action_noise_at(12000, a) == 0.1 and action_noise_at(13000, a) == 0.1
    b = parse(["--action_noise", "0.5", "--action_noise_end", "0.1", "--action_noise_decay_to", "4000"])  # from 0: as before
    assert action_noise_at(0, b) == 0.5
    np.testing.assert_allclose(action_noise_at(2000, b), 0.3)
    assert action_noise_at(4000, b) == 0.1


def test_pen_macmimic12k_is_pen_macmimic_plus_the_late_anneal():
    from supermimic_mlx.dex.train import PRESETS

    a = parse(["--preset", "pen_macmimic12k"])
    base = parse(["--preset", "pen_macmimic"])
    extra = dict(iterations=12000, pi_lr_end_mult=1.0, pi_lr_decay_from=8000, pi_lr_decay_to=12000, action_noise_end=0.1,
                 action_noise_decay_from=8000, action_noise_decay_to=12000)
    assert a.task == "hand2-pen-spin"
    assert PRESETS["pen_macmimic12k"] == dict(PRESETS["pen_macmimic"], **extra)
    for k, v in vars(base).items():
        assert getattr(a, k) == extra.get(k, v) or k == "preset", k
    for k, v in extra.items():
        assert getattr(a, k) == v
    np.testing.assert_allclose([pi_lr_scale(i, a) for i in (8000, 10000, 12000)], [1.0, 0.625, 0.25])
