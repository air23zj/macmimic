"""Pen-spin clip store: Wuji's retargeted pen clips rebased onto the fixed Hand 2 wrist mount."""

import numpy as np
import pytest

from supermimic_mlx.dex.pen.clips import PEN_DIR, ClipStore, load_recipe

# RIGHT_FIXED_WRIST_POSE_W of wuji-mjlab's pen-spin Hand 2 config: position, then the wxyz quaternion
MOUNT = (
    np.array([-0.028110361960901435, 0.00300004, 0.4952974018391883], np.float32),
    np.array([0.5416752204197018, 0.45451947767204376, 0.45451947767204376, 0.5416752204197018], np.float32),
)

pytestmark = pytest.mark.skipif(
    not (PEN_DIR / "clips" / "03_continuous_multi_axis" / "index.json").exists(),
    reason="the pen clips are missing: run tools/download_dex_assets.sh first",
)


def test_recipe_03_is_group_03():
    ids = load_recipe("03")
    assert len(ids) == 9 and all(i.startswith("03_") for i in ids)


def test_store_shapes_and_duration():
    s = ClipStore(load_recipe("03"), *MOUNT)
    assert s.qpos.shape[1] == 20 and s.link_pos.shape[1:] == (21, 3)
    assert abs(s.clip_len.sum() * 0.02 - 178.0) < 1.5


def test_lookup_clamps_at_clip_end():
    s = ClipStore(load_recipe("03"), *MOUNT)
    g = s.index(np.array([0]), np.array([10**6]))
    assert g[0] == s.clip_start[0] + s.clip_len[0] - 1


def test_bins_cover_every_frame_once():
    s = ClipStore(load_recipe("03"), *MOUNT)
    c, f = s.bins(25)
    assert len(c) == 360
    assert (f % 25 == 0).all() and (f < s.clip_len[c] - 1).all()
    assert len(set(zip(c.tolist(), f.tolist()))) == len(c)


def test_rebased_pen_is_consistent_with_its_velocity():
    s = ClipStore(load_recipe("03"), *MOUNT)
    n = int(s.clip_len[0])
    assert s.pen_pos.dtype == np.float32 and s.pen_pos.shape == (len(s.qpos), 3)
    np.testing.assert_allclose(np.linalg.norm(s.pen_quat, axis=1), 1.0, atol=1e-4)
    step = (s.pen_pos[1:n] - s.pen_pos[: n - 1]) / 0.02
    np.testing.assert_allclose(s.pen_lin_vel[: n - 1], step, atol=1e-4)
    np.testing.assert_allclose(s.pen_lin_vel[n - 1], s.pen_lin_vel[n - 2])  # the last frame repeats the one before
    np.testing.assert_allclose(s.qvel[n - 1], s.qvel[n - 2])
    assert np.isfinite(s.pen_ang_vel).all()
