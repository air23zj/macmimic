# SPDX-License-Identifier: Apache-2.0
"""Quality metrics of the GPC prior on synthetic trajectories (no simulator)."""

import math

import numpy as np
import pytest

from supermimic_mlx.gpc import quality as Q

T_FULL = 1000


def _stand(T, W):
    return np.full((T, W), 0.8), np.ones((T, W)), np.zeros((T, W, 2))


def test_fallen_thresholds():
    z = np.array([[0.8, 0.44, 0.8, 0.45]])
    up = np.array([[1.0, 1.0, 0.59, 0.6]])
    assert Q.fallen(z, up).tolist() == [[False, True, True, False]]


def test_stuck_and_recovered():
    z, up, xy = _stand(T_FULL, 3)
    z[100:, 0] = 0.2  # falls at 100, stays put (within 0.1 m)
    xy[100:, 0, 0] = np.linspace(0, 0.1, T_FULL - 100)
    z[100:, 1] = 0.2  # falls and crawls 5 m (never 50 frames within 0.2 m)
    xy[100:, 1, 0] = np.linspace(0, 0.5, T_FULL - 100) * 10  # fast crawl
    # world 2 never falls
    fallen = Q.fallen(z, up)
    stuck = Q.stuck(fallen, xy)
    assert stuck.tolist() == [True, False, False]
    assert Q.survival_rate(fallen) == pytest.approx(1 / 3)
    assert Q.fall_stuck_rate(stuck) == pytest.approx(1 / 3)
    assert Q.recovered_rate(fallen, stuck) == pytest.approx(1 / 3)


def test_fallen_world_that_gets_up_is_recovered():
    z, up, xy = _stand(T_FULL, 1)
    z[100:130, 0] = 0.2  # 30 fallen frames only
    fallen = Q.fallen(z, up)
    stuck = Q.stuck(fallen, xy)
    assert not stuck[0]
    assert Q.recovered_rate(fallen, stuck) == 1.0
    assert Q.survival_rate(fallen) == 0.0


def test_stuck_onset_is_first_window():
    z, up, xy = _stand(200, 1)
    z[80:, 0] = 0.2
    first = Q.stuck_onset(Q.fallen(z, up), xy)
    assert first.tolist() == [80]


def test_short_window_is_never_stuck():
    z, up, xy = _stand(40, 2)
    z[:, :] = 0.1
    fallen = Q.fallen(z, up)
    assert Q.stuck(fallen, xy).tolist() == [False, False]
    assert Q.stuck_onset(fallen, xy).tolist() == [40, 40]


def test_identical_samples_have_zero_pose_apd():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 2, 1, 5, 3))
    pose = np.repeat(base, 4, axis=2)
    assert Q.pose_apd(pose) == 0.0


def test_pose_apd_value_and_frame_limit():
    pose = np.zeros((10, 1, 2, 4, 3))
    pose[:, 0, 1, :, 0] = 2.0  # each body 2 m apart in x -> RMS per body 2
    assert Q.pose_apd(pose) == pytest.approx(2.0)
    pose2 = np.concatenate([pose, np.zeros((5, 1, 2, 4, 3))])  # extra frames beyond the window
    assert Q.pose_apd(pose2, frames=10) == pytest.approx(2.0)
    assert Q.pose_apd(pose2, frames=15) == pytest.approx(2.0 * 10 / 15)


def test_single_sample_pose_apd_is_zero():
    assert Q.pose_apd(np.ones((20, 3, 1, 4, 3))) == 0.0


def test_root_apd_prefix_and_pair_drop():
    T = 100
    xy = np.zeros((T, 1, 3, 2))
    xy[:, 0, 1, 0] = 1.0  # sample 1 is 1 m from sample 0
    xy[:, 0, 2, 0] = 3.0  # sample 2 is 3 m from 0
    stuck_at = np.array([[T, T, 30]])  # sample 2 stuck at frame 30: its pairs drop (< 50)
    apd, pairs = Q.root_apd(xy, stuck_at)
    assert pairs == 2  # ordered pairs (0,1), (1,0)
    assert apd == pytest.approx(1.0)


def test_root_apd_uses_common_prefix():
    T = 100
    xy = np.zeros((T, 1, 2, 2))
    xy[:, 0, 1, 0] = np.arange(T) * 0.01  # distance grows 0..0.99
    apd, pairs = Q.root_apd(xy, np.array([[T, 60]]))
    assert pairs == 2
    assert apd == pytest.approx(np.arange(60).mean() * 0.01)


def test_root_apd_no_pairs_is_finite():
    apd, pairs = Q.root_apd(np.zeros((10, 2, 3, 2)), np.full((2, 3), 10))
    assert (apd, pairs) == (0.0, 0)


def test_straight_constant_velocity_has_zero_jerk():
    t = np.arange(100)[:, None, None, None] * 0.02
    pos = np.broadcast_to(t * np.array([1.0, 0.5, 0.0]), (100, 2, 3, 3)).copy()
    out = Q.normalized_jerk(pos)
    assert out["valid_fraction"] == 1.0
    assert out["mean"] == pytest.approx(0.0, abs=1e-6)
    assert out["median"] == pytest.approx(0.0, abs=1e-6)


def test_normalized_jerk_positive_for_oscillation_and_dimensionless():
    t = np.arange(100) * 0.02
    pos = np.zeros((100, 1, 1, 3))
    pos[:, 0, 0, 0] = np.sin(2 * math.pi * 3 * t)
    a = Q.normalized_jerk(pos)["mean"]
    b = Q.normalized_jerk(pos * 7.0)["mean"]  # scaling the path leaves it unchanged
    assert a > 0 and a == pytest.approx(b)


def test_stationary_body_windows_are_skipped():
    pos = np.zeros((100, 2, 2, 3))
    out = Q.normalized_jerk(pos)
    assert out["valid_fraction"] == 0.0
    assert out["mean"] == 0.0 and out["median"] == 0.0
    assert not any(math.isnan(v) for v in out.values())


def test_jerk_window_longer_than_trajectory():
    out = Q.normalized_jerk(np.random.default_rng(0).normal(size=(10, 1, 2, 3)))
    assert out["valid_fraction"] == 0.0


def _record(S=4, N=3, T=T_FULL, fall_world=None, floor_starts=()):
    W = S * N
    z, up, xy = _stand(T, W)
    rec = {
        "pelvis_z": z.astype(np.float16),
        "upright": up.astype(np.float16),
        "pelvis_xy": xy.astype(np.float32),
        "body_world": np.zeros((T, W, 3, 3), np.float32),
        "body_heading": np.zeros((T, W, 3, 3), np.float16),
    }
    rng = np.random.default_rng(1)
    rec["body_world"] += rng.normal(size=(T, W, 3, 3)).astype(np.float32) * 0.01
    if fall_world is not None:
        rec["pelvis_z"][100:, fall_world] = 0.2
    return rec


def _groups(S, floor=()):
    floor_mask = np.zeros(S, bool)
    floor_mask[list(floor)] = True
    return {"all": np.ones(S, bool), "upright": ~floor_mask, "floor": floor_mask}


def test_summarize_keys_and_values():
    S, N = 4, 3
    base = _record(S, N, fall_world=0)  # world 0 = start 0 sample 0 falls, stuck
    record = {"free": base, "push_2.4mps": _record(S, N), "push_9.8mps": _record(S, N)}
    out = Q.summarize(record, _groups(S, floor=(3,)), N, feet=(0, 1))
    assert out["free/all/full/survival_rate"] == pytest.approx(11 / 12)
    assert out["free/all/full/fall_stuck_rate"] == pytest.approx(1 / 12)
    assert out["free/upright/full/survival_rate"] == pytest.approx(8 / 9)
    assert out["free/floor/full/survival_rate"] == 1.0
    assert out["free/all/starts"] == 4 and out["free/floor/starts"] == 1
    assert out["push_2.4mps/all/10s/survival_rate"] == 1.0
    assert out["free/all/10s/recovered_rate"] == 0.0
    assert out["free/all/10s/ever_fallen_rate"] == pytest.approx(1 / 12)
    assert len(out["free/all/10s/per_start_fall_stuck_rate"]) == 4
    for k in ("apd_pose_m", "apd_root_m", "apd_root_pairs"):
        assert f"free/all/10s/{k}" in out
    for k in (
        "norm_jerk_mean",
        "norm_jerk_median",
        "foot_norm_jerk_median",
        "jerk_valid_window_fraction",
        "mean_accel_mps2",
    ):
        assert f"free/all/full/{k}" in out
    assert all(not isinstance(v, float) or not math.isnan(v) for v in out.values())


def test_summarize_no_floor_starts_has_no_floor_keys():
    S, N = 2, 2
    record = {"free": _record(S, N)}
    out = Q.summarize(record, _groups(S), N)
    assert not any("/floor/" in k for k in out)
    assert "free/upright/full/survival_rate" in out


def test_summarize_short_record_has_no_error_or_nan():
    S, N = 2, 2
    record = {"free": _record(S, N, T=15)}
    out = Q.summarize(record, _groups(S), N)
    assert out["free/all/full/survival_rate"] == 1.0
    assert out["free/all/10s/apd_root_pairs"] == 0
    assert "free/all/10s/apd_root_m" not in out
    assert "free/all/full/norm_jerk_mean" not in out
    assert all(not isinstance(v, float) or not math.isnan(v) for v in out.values())


def test_summarize_identical_samples_apd_zero():
    S, N = 2, 3
    rec = _record(S, N)
    for k in ("body_heading", "pelvis_xy"):
        a = rec[k].reshape(rec[k].shape[0], S, N, *rec[k].shape[2:])
        a[:] = a[:, :, :1]
    out = Q.summarize({"free": rec}, _groups(S), N)
    assert out["free/all/10s/apd_pose_m"] == 0.0 and out["free/all/10s/apd_root_m"] == 0.0


def _summary(survival, stuck):
    return {"free/upright/full/survival_rate": survival, "push_2.4mps/all/full/fall_stuck_rate": stuck}


@pytest.mark.parametrize(
    "survival,stuck,ok",
    [
        (0.90, 0.10, True),
        (0.95, 0.05, True),
        (0.89, 0.05, False),
        (0.95, 0.11, False),
        (0.80, 0.30, False),
    ],
)
def test_passes_bar(survival, stuck, ok):
    passed, vals = Q.passes_bar(_summary(survival, stuck))
    assert passed is ok
    assert vals == {"survival_rate": survival, "fall_stuck_rate": stuck}


def test_passes_bar_missing_key_fails_without_error():
    passed, vals = Q.passes_bar({"push_2.4mps/all/full/fall_stuck_rate": 0.0})
    assert passed is False and vals["survival_rate"] is None


def test_normalized_jerk_cubic_path_hand_value():
    # x = c t^3: the third difference is 6 c dt^3 (jerk 6c) at 17 samples per 20-frame window, the path is c (19 dt)^3,
    # dur = 19 dt, so nj = sqrt(0.5 * 17 * 36 / 19) whatever c and dt are.
    dt, c = 0.02, 1.7
    t = np.arange(20) * dt
    pos = np.zeros((20, 1, 1, 3))
    pos[:, 0, 0, 0] = c * t**3
    out = Q.normalized_jerk(pos, dt=dt)
    assert out["valid_windows"] == 1
    assert out["mean"] == pytest.approx(math.sqrt(0.5 * 17 * 36 / 19))


def test_summarize_refuses_float16_positions():
    S, N = 2, 2
    for key in ("body_world", "pelvis_xy"):
        rec = _record(S, N, T=60)
        rec[key] = rec[key].astype(np.float16)
        with pytest.raises(ValueError, match=key):
            Q.summarize({"free": rec}, _groups(S), N)
