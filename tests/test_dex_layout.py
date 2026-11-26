"""The released checkpoints' layout (Dex-Supermimic's first commit, `--release_layout`): a simulator context of every
active collision geom's friction (hand, then cube; 22 x 3) and the 40 gain ratios, a critic frame with 3 DR ratios
(object mass, joint damping, object size) and a 512-256-128 critic. The learner built on it has the released modules'
input sizes."""

import numpy as np
import pytest

from supermimic_mlx.dex.learner import Learner, LearnerCfg
from supermimic_mlx.dex.sim import DexEnv

RELEASED = {"wm": 193, "critic": 268, "fail_head": 326}  # model_hand2_reorient_8000.pt: norm.mean sizes


@pytest.fixture(scope="module")
def envs():
    return DexEnv(8, seed=3, release_layout=True), DexEnv(8, seed=3)


def test_release_context_is_raw_collision_friction_then_gains(envs):
    rel, head = envs
    assert rel.xi.shape == (8, 106) and head.xi.shape == (8, 46)
    m = rel.model
    ids = rel.events.ix.collision_geoms
    assert len(ids) == 22
    assert all(m.geom_contype[g] or m.geom_conaffinity[g] for g in ids)
    np.testing.assert_array_equal(rel.xi[:, :66], rel.events._field("geom_friction")[:, ids, :].reshape(8, 66).astype(np.float32))
    np.testing.assert_array_equal(rel.xi[:, 66:], head.xi[:, 6:])  # same worlds (same seed): the same gain ratios
    assert np.ptp(rel.xi[:, 0]) > 0  # randomized per world


def test_release_layout_learner_matches_released_module_sizes(envs):
    rel, head = envs
    L = Learner(rel.task, rel.xi.shape[1], LearnerCfg(wm_hidden=(16, 16, 16), critic_hidden=(512, 256, 128)))
    assert L.wm.norm.mean.shape[0] == RELEASED["wm"]
    assert L.critic.norm.mean.shape[0] == RELEASED["critic"]
    assert L.fail.norm.mean.shape[0] == RELEASED["fail_head"]
    assert [lay.weight.shape[0] for lay in L.critic.net.layers] == [512, 256, 128, 1]
    H = Learner(head.task, head.xi.shape[1], LearnerCfg(wm_hidden=(16, 16, 16)))
    assert H.critic.norm.mean.shape[0] == 165 + 46


def test_release_frame_keeps_mass_damping_size(envs):
    import mlx.core as mx

    rel, head = envs
    x, mem, aux = mx.array(rel.state()), rel.mem, rel.aux()
    f_rel = np.array(rel.task.task_frame(x, mem, aux))
    f_head = np.array(head.task.task_frame(x, mem, aux))
    assert f_rel.shape == (8, 162) and f_head.shape == (8, 165)
    assert rel.task.frame_dim == 162 and head.task.frame_dim == 165
    dr_at = 165 - 6 - 6  # the six DR ratios sit before the palm rotation (6D)
    np.testing.assert_allclose(f_rel[:, dr_at : dr_at + 3], rel.dr[:, [1, 4, 5]])
    np.testing.assert_allclose(f_rel[:, :dr_at], f_head[:, :dr_at])
    np.testing.assert_allclose(f_rel[:, dr_at + 3 :], f_head[:, dr_at + 6 :])
