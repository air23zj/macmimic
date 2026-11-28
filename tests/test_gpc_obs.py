"""Proprioception-only observation and the robot-relative reference window (super-gpc's torso alignment)."""

import glob
import os

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.kinematics import Kinematics
from supermimic_mlx.mdp import MDP
from supermimic_mlx.motion import TORSO, MotionLib
from supermimic_mlx.robots import g1

need_motion = pytest.mark.skipif(
    not (os.path.exists(g1.MJCF_PATH) and glob.glob(os.path.join(g1.MOTION_DIR, "*.csv"))),
    reason="run tools/download_data.sh first",
)
rng = np.random.default_rng(3)
K, STRIDE = 10, 5


@pytest.fixture(scope="module")
def world():
    kin = Kinematics()
    files = sorted(glob.glob(os.path.join(g1.MOTION_DIR, "*.csv")))[:2]
    motion = MotionLib(files, kin, g1.load_motion)
    motion.goal_stride = STRIDE
    return kin, motion


def yaw_np(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def yaw_of(R):
    n = np.hypot(R[0, 0], R[1, 0])
    return yaw_np(np.arctan2(R[1, 0] / n, R[0, 0] / n))


def frames(motion, n):
    return mx.array(rng.integers(0, motion.num_frames, n).astype(np.int32))


def state_at(motion, f, noise=0.05):
    p, R, v, w, q, qd = (mx.array(x) for x in motion.ref_state_np(np.array(f)))
    return p + noise, R, v, w, q + noise, qd


def random_torso(n):
    """Tilted torso poses: yaw times a small random rotation."""
    Rs, ps = [], rng.uniform(-1, 1, (n, 3)).astype(np.float32)
    for _ in range(n):
        a = rng.normal(size=3) * 0.2
        th = np.linalg.norm(a)
        k = a / th
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        tilt = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
        Rs.append(yaw_np(rng.uniform(-3, 3)) @ tilt)
    return ps, np.array(Rs, dtype=np.float32)


@need_motion
def test_proprio_only_obs_is_the_first_93_channels(world):
    kin, motion = world
    full, prop = MDP(kin, motion, 40), MDP(kin, motion, 40, proprio_only=True)
    f = frames(motion, 6)
    S = state_at(motion, f)
    J = full.num_j
    a_prev = mx.array(rng.normal(size=(6, J)).astype(np.float32))
    xi = mx.array(rng.normal(size=(6, 40)).astype(np.float32))
    o_full, o_prop = full.obs(S, a_prev, xi, f), prop.obs(S, a_prev, xi, f)
    assert full.obs_dim == 99 and prop.obs_dim == 93 and o_prop.shape[-1] == 93
    np.testing.assert_array_equal(np.array(o_prop), np.array(o_full)[..., :93])
    assert prop.obs_noise.shape == (93,) and full.obs_noise.shape == (99,)
    np.testing.assert_array_equal(np.array(prop.obs_noise), np.array(full.obs_noise)[:93])
    assert prop.add_noise(o_prop).shape == o_prop.shape


@need_motion
def test_goal_is_motion_goal_when_off(world):
    kin, motion = world
    mdp = MDP(kin, motion, 40)
    f = frames(motion, 8)
    S = state_at(motion, f)
    np.testing.assert_array_equal(np.array(mdp.goal(S, f, K)), np.array(motion.goal(f, K)))


@need_motion
def test_aligned_goal_on_the_reference_is_heading_free(world):
    _, motion = world
    f = frames(motion, 8)
    p_t, R_t = motion.body_p[f, TORSO], motion.body_R[f, TORSO]
    g = motion.goal_aligned(f, K, p_t, R_t)
    assert g.shape == (8, motion.goal_dim(K))
    np.testing.assert_allclose(np.array(g[:, :3]), 0, atol=1e-5)
    Q = mx.array(yaw_np(1.0).astype(np.float32))
    c = mx.array([2.0, -3.0, 0.0])
    g2 = motion.goal_aligned(f, K, mx.einsum("ij,bj->bi", Q, p_t) + c, mx.einsum("ij,bjk->bik", Q, R_t))
    np.testing.assert_allclose(np.array(g2), np.array(g), atol=1e-5)


@need_motion
def test_aligned_goal_is_invariant_to_robot_yaw_and_xy_shift(world):
    _, motion = world
    n = 8
    f = frames(motion, n)
    p, R = random_torso(n)
    Q = yaw_np(0.7).astype(np.float32)
    c = np.array([1.5, -2.0, 0.0], dtype=np.float32)
    g = motion.goal_aligned(f, K, mx.array(p), mx.array(R))
    g2 = motion.goal_aligned(f, K, mx.array(p @ Q.T + c), mx.array(Q @ R))
    np.testing.assert_allclose(np.array(g2), np.array(g), atol=1e-5)


def aligned_np(motion, f, K, p_t, R_t, idx=None):
    m = {k: np.array(getattr(motion, k)) for k in ("body_p", "body_R", "body_v", "body_w", "q", "qd")}
    out = []
    for b in range(len(f)):
        rp, rR = m["body_p"][f[b], TORSO], m["body_R"][f[b], TORSO]
        R_yaw = yaw_of(R_t[b])
        M = R_yaw.T @ yaw_of(R_t[b] @ rR.T)
        anchor = np.array([p_t[b, 0], p_t[b, 1], rp[2]])
        row = []
        for k in range(K):
            fa = idx[b][k] if idx is not None else min(f[b] + STRIDE * k, motion.clip_end_np[motion.clip_id_np[f[b]]])
            pos = M @ (m["body_p"][fa, TORSO] - rp) + R_yaw.T @ (anchor - p_t[b])
            rot = (M @ m["body_R"][fa, TORSO])[:, :2].reshape(6)
            row.append(np.concatenate((pos, rot, M @ m["body_v"][fa, TORSO], M @ m["body_w"][fa, TORSO],
                                       m["q"][fa], 0.1 * m["qd"][fa])))  # fmt: skip
        out.append(np.concatenate(row))
    return np.array(out)


@need_motion
def test_aligned_goal_matches_a_numpy_reference(world):
    _, motion = world
    f = np.array(frames(motion, 8))
    p, R = random_torso(8)
    got = motion.goal_aligned(mx.array(f), K, mx.array(p), mx.array(R))
    np.testing.assert_allclose(np.array(got), aligned_np(motion, f, K, p.astype(np.float64), R.astype(np.float64)),
                               atol=1e-5)  # fmt: skip


@need_motion
def test_aligned_goal_clamps_at_the_clip_end(world):
    _, motion = world
    end = int(motion.clip_end_np[0])
    f = np.array([end - 3, end - 3], dtype=np.int32)
    p, R = random_torso(2)
    idx = [[min(end - 3 + STRIDE * k, end) for k in range(K)]] * 2
    assert max(idx[0]) == end and idx[0][-1] == end
    got = motion.goal_aligned(mx.array(f), K, mx.array(p), mx.array(R))
    want = aligned_np(motion, f, K, p.astype(np.float64), R.astype(np.float64), idx=idx)
    np.testing.assert_allclose(np.array(got), want, atol=1e-5)


@need_motion
def test_aligned_goal_gradient_reaches_the_robot_state(world):
    kin, motion = world
    mdp = MDP(kin, motion, 40, goal_robot_relative=True)
    f = frames(motion, 4)
    p, R, v, w, q, qd = state_at(motion, f)
    p_t0, R_t0 = mdp.torso_pose((p, R, v, w, q, qd))
    assert p_t0.shape == (4, 3) and R_t0.shape == (4, 3, 3)

    def loss(p):
        return mdp.goal((p, R, v, w, q, qd), f, K).sum()

    g = np.array(mx.grad(loss)(p))
    assert np.isfinite(g).all() and np.abs(g).sum() > 0


@need_motion
def test_torso_pose_is_the_reference_torso_on_reference_states(world):
    kin, motion = world
    mdp = MDP(kin, motion, 40)
    f = frames(motion, 8)
    p_t, R_t = mdp.torso_pose(state_at(motion, f, noise=0.0))
    np.testing.assert_allclose(np.array(p_t), np.array(motion.body_p[f, TORSO]), atol=1e-5)
    np.testing.assert_allclose(np.array(R_t), np.array(motion.body_R[f, TORSO]), atol=1e-5)


@need_motion
def test_goal_is_goal_aligned_of_the_torso_pose_when_robot_relative(world):
    kin, motion = world
    mdp = MDP(kin, motion, 40, goal_robot_relative=True)
    f = frames(motion, 8)
    S = state_at(motion, f)
    want = motion.goal_aligned(f, K, *mdp.torso_pose(S))
    np.testing.assert_array_equal(np.array(mdp.goal(S, f, K)), np.array(want))
