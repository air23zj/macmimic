"""`--late_from` with `--late_pi_batch` / `--late_wm_batches`: from that iteration on, the policy update uses another
number of starts and the world model another number of updates. The seeds part between iterations 1,500 and 2,100,
where 2,048 starts plateau and 4,096 keep climbing; 2,048 x 6 world-model updates and 4,096 x 3 cost the same time on
the M4 Pro, so the late phase can trade world-model updates for a less noisy actor gradient at no cost."""

from supermimic_mlx.dex.train import parse, pi_batch_at, wm_batches_at


def test_off_by_default():
    a = parse(["--pi_batch", "2048", "--wm_batches", "6"])
    assert [pi_batch_at(i, a) for i in (0, 1500, 10_000)] == [2048] * 3
    assert [wm_batches_at(i, a) for i in (0, 1500, 10_000)] == [6] * 3


def test_the_late_values_apply_from_the_switch_on():
    a = parse(["--pi_batch", "2048", "--wm_batches", "6", "--late_from", "1200", "--late_pi_batch", "4096", "--late_wm_batches", "3"])
    assert (pi_batch_at(1199, a), wm_batches_at(1199, a)) == (2048, 6)
    assert (pi_batch_at(1200, a), wm_batches_at(1200, a)) == (4096, 3)
    assert (pi_batch_at(5000, a), wm_batches_at(5000, a)) == (4096, 3)


def test_one_late_value_alone_keeps_the_other():
    a = parse(["--pi_batch", "2048", "--wm_batches", "6", "--late_from", "100", "--late_pi_batch", "4096"])
    assert (pi_batch_at(200, a), wm_batches_at(200, a)) == (4096, 6)


def test_late_critic_epochs_and_head_interval():
    from supermimic_mlx.dex.train import critic_epochs_at, head_every_at

    a = parse(["--critic_epochs", "2", "--head_every", "3", "--late_from", "1000", "--late_critic_epochs", "3", "--late_head_every", "2"])
    assert (critic_epochs_at(999, a), head_every_at(999, a)) == (2, 3)
    assert (critic_epochs_at(1000, a), head_every_at(1000, a)) == (3, 2)
    b = parse(["--critic_epochs", "3", "--head_every", "2"])
    assert (critic_epochs_at(5000, b), head_every_at(5000, b)) == (3, 2)


def test_policy_update_runs_the_given_critic_epochs():
    import mlx.core as mx
    import numpy as np

    from supermimic_mlx.dex.learner import Learner, LearnerCfg
    from supermimic_mlx.dex.sim import DexEnv

    env = DexEnv(8, seed=1)
    L = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(16, 16), pi_batch=8, horizon=2, critic_epochs=5, critic_rows=4), seed=0)
    calls = []
    f = L._v_c
    L._v_c = lambda *a: calls.append(1) or f(*a)
    from supermimic_mlx.dex.buffer import DexReplay
    from supermimic_mlx.dex.train import fields

    buf = DexReplay(4, 8, fields(8), seed=1)
    for _ in range(4):
        rec, _ = env.step(mx.zeros((8, 20)))
        buf.add(rec)
    st = buf.sample_starts(8, ["x", "m", "aux", "hist"])
    w = {k: mx.array(v) for k, v in st.items() if k != "env"}
    w["xi"], w["bias"] = mx.array(env.xi[st["env"]]), mx.array(env.bias[st["env"]])
    L.policy_update(w, 1e-4, 0.0, np.random.default_rng(0), 1.0, critic_epochs=2)
    assert len(calls) == 2 * L.cfg.critic_minibatches
    calls.clear()
    L.policy_update(w, 1e-4, 0.0, np.random.default_rng(0))
    assert len(calls) == 5 * L.cfg.critic_minibatches
