"""Simulator and motion-library support for GPC Stage 2: train/val split, uniform bins on a clip subset, pushes,
reward-free stepping with frame clamping."""

import glob
import hashlib
import os

import numpy as np
import pytest

from supermimic_mlx.kinematics import Kinematics
from supermimic_mlx.mdp import MDP
from supermimic_mlx.motion import MotionLib
from supermimic_mlx.robots import g1
from supermimic_mlx.sim import TrackingSim, XiLayout

pytestmark = pytest.mark.skipif(not glob.glob(os.path.join(g1.MOTION_DIR, "*.csv")), reason="needs data/lafan1_g1")


@pytest.fixture(scope="module")
def env():
    kin = Kinematics()
    motion = MotionLib.from_dir(g1.MOTION_DIR, kin, g1.load_motion)
    layout = XiLayout()
    return motion, MDP(kin, motion, layout.dim), layout


def test_split_is_deterministic_and_about_ten_percent(env):
    motion, _, _ = env
    train, val = motion.split()
    train2, val2 = motion.split(10)
    assert (train == train2).all() and (val == val2).all()
    assert train.dtype == val.dtype == np.int64
    assert (np.diff(train) > 0).all() and (np.diff(val) > 0).all()
    assert sorted(train.tolist() + val.tolist()) == list(range(len(motion.names)))
    expect = [c for c, n in enumerate(motion.names) if int(hashlib.sha256(n.encode()).hexdigest(), 16) % 100 < 10]
    assert val.tolist() == expect
    assert 0 < len(val) <= 0.25 * len(motion.names)
    assert len(motion.split(0)[1]) == 0 and len(motion.split(100)[0]) == 0


def test_a_mirrored_take_stays_in_its_originals_split():
    class Lib:
        names = [f"clip{i}{m}" for i in range(300) for m in ("", "_M")]

    train, val = MotionLib.split(Lib, 10)
    where = {n: c in set(val.tolist()) for c, n in enumerate(Lib.names)}
    assert 0 < len(val) < len(Lib.names) // 2
    assert all(where[f"clip{i}"] == where[f"clip{i}_M"] for i in range(300))


def test_uniform_bins_hit_only_the_subset_and_cover_it(env):
    motion, mdp, layout = env
    train, _ = motion.split()
    subset = train[:3]
    sim = TrackingSim(4, motion, mdp, layout, uniform_bins=True, clip_subset=subset, seed=1)
    allowed = np.nonzero(np.isin(motion.bin_clip_np, subset))[0]
    w0 = sim.bin_w_avg.copy()
    seen = set()
    for _ in range(40):
        f, bins = sim.sample_frames(500)
        assert np.isin(bins, allowed).all()
        assert np.isin(motion.clip_id_np[f], subset).all()
        assert (motion.frame_bin_np[f] == bins).all()
        seen |= set(bins.tolist())
    assert seen == set(allowed.tolist())
    assert (sim.bin_w_avg == w0).all()


def test_uniform_bins_without_subset_use_all_bins(env):
    motion, mdp, layout = env
    sim = TrackingSim(2, motion, mdp, layout, uniform_bins=True, seed=2)
    _, bins = sim.sample_frames(20000)
    assert len(np.unique(bins)) > 0.85 * motion.num_bins  # expected ~0.90 (coupon collector)


def test_subset_arguments_are_validated(env):
    motion, mdp, layout = env
    with pytest.raises(ValueError, match="uniform_bins"):
        TrackingSim(2, motion, mdp, layout, clip_subset=np.array([0]))
    with pytest.raises(ValueError, match="empty"):
        TrackingSim(2, motion, mdp, layout, uniform_bins=True, clip_subset=np.array([], dtype=np.int64))


def test_push_changes_only_root_xy_velocity(env):
    motion, mdp, layout = env
    sim = TrackingSim(4, motion, mdp, layout, eval_mode=True, seed=3)
    qv0, qp0 = sim.qvel.copy(), sim.qpos.copy()
    dv = np.array([[1.0, -2.0], [0.5, 0.25]])
    sim.push(np.array([1, 3]), dv)
    d = sim.qvel - qv0
    assert np.allclose(d[[1, 3], 0:2], dv)
    d[[1, 3], 0:2] = 0
    assert (d == 0).all()
    assert (sim.qpos == qp0).all()


def test_reward_free_stepping_clamps_at_the_clip_end(env):
    motion, mdp, layout = env
    c = int(np.argmin(motion.clip_len_np))
    sim = TrackingSim(2, motion, mdp, layout, eval_mode=True, seed=4)
    start, end = int(motion.clip_start_np[c]), int(motion.clip_end_np[c])
    sim.reset(np.arange(2), frames=np.array([start, start]))
    a = np.zeros((2, sim.J), np.float32)
    for _ in range(int(1.5 * motion.clip_len_np[c])):
        out = sim.step_core(a, reward=False)
        assert (out["r"] == 0).all()
        assert ((sim.f >= start) & (sim.f <= end)).all()
        assert ((out["f"] >= start) & (out["f"] <= end)).all()
    assert (sim.f == end).all()
    assert not out["done"].any()  # the clip end does not time the episode out


def test_reward_free_stepping_has_no_reference_termination(env):
    motion, mdp, layout = env
    sim = TrackingSim(2, motion, mdp, layout, eval_mode=True, seed=5)
    sim.reset(np.arange(2), frames=np.array([0, 0]))
    sim.qpos[:, 2] += 5.0  # far from the reference: would terminate with a reward
    out = sim.step_core(np.zeros((2, sim.J), np.float32), reward=False)
    assert not out["term"].any()


def test_reward_free_stepping_still_times_out_on_max_episode_steps(env):
    motion, mdp, layout = env
    sim = TrackingSim(2, motion, mdp, layout, max_episode_steps=3, seed=6, randomize=False, reset_noise=False)
    a = np.zeros((2, sim.J), np.float32)
    dones = [sim.step_core(a, reward=False)["done"].all() for _ in range(3)]
    assert dones == [False, False, True]
