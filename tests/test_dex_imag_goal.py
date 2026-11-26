"""`--imag_goal_frac f --imag_goal_max a`: a fraction f of the policy update's imagined starts get a new goal within a
rad of the cube's current orientation (success timers cleared, the observation history's cube-to-goal error
re-expressed for the new goal). The world model never sees the goal (the task state is derived from the predicted
states), so this changes only the start distribution of imagination: the replay rarely holds near-goal states before
the policy can reach goals, so the success window and its hold bonus are almost never imagined until then."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.learner import LearnerCfg, relabel_goals
from supermimic_mlx.dex.mdp import angle, random_rotations, unpack
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import parse
from supermimic_mlx.rotations import mm3

TIMERS = ("hold", "goal_timer", "in_window", "window_timer", "reward_window_timer", "reward_hold", "reward_hold_snapshot", "within")


def _setup(n=16):
    env = DexEnv(n, seed=4)
    task = env.task
    xs = []
    for i in range(3):
        rec, _ = env.step(mx.random.uniform(-0.3, 0.3, (n, 20), key=mx.random.key(i)))
        xs.append(mx.array(rec["x1"]))
    goal = mm3(task.tag_R_palm, random_rotations(n, mx.random.key(9)))
    mem = task.reset_memory(n, goal)
    for k in TIMERS:
        mem[k] = mx.full((n,), 3.0)
    mem["age"], mem["cage"] = mx.full((n,), 7.0), mx.zeros((n,))
    aux = {"palm_p": mx.zeros((n, 3))}
    hist = mx.stack([task.observation(x, mem, aux) for x in xs], 1)
    return task, xs, mem, hist, aux


def test_off_by_default():
    assert LearnerCfg().imag_goal_frac == 0.0
    a = parse([])
    assert a.imag_goal_frac == 0.0


def test_all_relabeled_goals_near_the_cube_and_history_matches():
    task, xs, mem, hist, aux = _setup()
    x = xs[-1]
    m2, h2 = relabel_goals(task, x, mem, hist, 1.0, 0.8, mx.random.key(3))
    th = np.array(angle(unpack(x)[3], m2["goal"]))
    assert (th <= 0.8 + 1e-4).all() and th.max() > 0.3
    want = mx.stack([task.observation(xi, m2, aux) for xi in xs], 1)
    np.testing.assert_allclose(np.array(h2), np.array(want), atol=2e-5)
    for k in TIMERS:
        assert np.array(m2[k]).max() == 0.0
    np.testing.assert_array_equal(np.array(m2["age"]), np.array(mem["age"]))
    np.testing.assert_array_equal(np.array(m2["count"]), np.array(mem["count"]))


def test_a_fraction_keeps_the_rest_unchanged():
    task, xs, mem, hist, aux = _setup(64)
    m2, h2 = relabel_goals(task, xs[-1], mem, hist, 0.25, 0.8, mx.random.key(5))
    same = np.array((mx.abs(m2["goal"] - mem["goal"]).max(axis=(-2, -1)) == 0))
    assert 0 < (~same).sum() < 40
    np.testing.assert_array_equal(np.array(h2)[same], np.array(hist)[same])
    np.testing.assert_array_equal(np.array(m2["hold"])[same], np.array(mem["hold"])[same])
    assert np.array(m2["hold"])[~same].max() == 0.0
