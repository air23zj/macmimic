# SPDX-License-Identifier: Apache-2.0
"""Closed-loop quality metrics of a Stage 2 prior (fall, stuck, recovery, pose / root APD, normalized jerk) in NumPy.

Ported from super-gpc (https://github.com/DollhouseRobotics/super-gpc, commit b5639f0, Apache-2.0):
``stuck_onset``, ``pairwise``, ``normalized_jerk``, ``metrics`` and ``_metrics`` of
``src/super_gpc/tasks/tracking/rl/stage2_quality.py`` (lines 147-237), with its constants (lines 33-40). Changes: torch
to NumPy over recorded arrays laid out time-first (T, W) instead of (condition, start, sample, frame); the rollouts are
not here (MacMimic's run in Task 5); the stuck windows and the jerk windows are computed in loops over the window
length / the windows so the 768 x 1000 x B x 3 recording is never expanded 20-50 fold; degenerate inputs (no group
starts, a window under 50 frames, no sample pairs, zero path) give no NaN: the undefined metric is left out of the
summary; ``passes_bar`` is added (the Stage 2 pass bar of the spec). The foot indices are an argument (the source reads
G1.TRACKED_BODIES); metric names are the source's.

Record schema (produced by the quality rollouts, Task 5)
--------------------------------------------------------
``record``: dict keyed by condition name, ``"free"``, ``"push_2.4mps"``, ``"push_9.8mps"`` (``condition_name``), each a
dict of arrays over T steps and W = S x N worlds ordered start-major (world w = start s * N + sample n); any may be
``pelvis_z``, ``upright`` and ``body_heading`` may be float16 (converted to float64 inside); ``body_world`` and
``pelvis_xy`` must be float32 or float64 (world positions: float16 resolution, 0.002 to 0.004 m several metres from the
origin, would swamp the third differences of the jerk and the second differences of the acceleration), and
``summarize`` raises ValueError for float16 there::

    pelvis_z      (T, W)           pelvis height
    upright       (T, W)           R[2, 2], the body z axis dotted with world z
    pelvis_xy     (T, W, 2)        pelvis world position, horizontal
    body_world    (T, W, B, 3)     tracked bodies, world frame
    body_heading  (T, W, B, 3)     tracked bodies relative to the pelvis in its yaw-only heading frame

``groups``: dict of group name (``"all"``, ``"upright"``, ``"floor"``) to a boolean start mask (S,). A group with no
starts yields no keys at all (never an error).

``summarize(record, groups, samples_per_start, feet=None)`` returns a flat dict keyed
``{condition}/{group}/{window}/<metric>`` plus ``{condition}/{group}/starts``. Windows: ``10s`` = the first 500 frames,
``full`` = all T. Metrics per window: ``fall_stuck_rate``, ``ever_fallen_rate``, ``recovered_rate``, ``survival_rate``
(both windows; ``per_start_fall_stuck_rate``, a list, for the ``all`` group only); ``10s`` only: ``apd_pose_m``,
``apd_root_m``, ``apd_root_pairs``; ``full`` only: ``norm_jerk_mean``, ``norm_jerk_median``,
``foot_norm_jerk_median`` (when ``feet`` indices are given), ``jerk_valid_window_fraction``, ``mean_accel_mps2``.
``apd_pose_m`` needs 2 samples per start, ``apd_root_m`` at least one pair sharing 50 non-stuck frames, the jerk
statistics at least one window with path >= 0.01 m: otherwise those keys are absent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

POLICY_HZ = 50
FALL_HEIGHT_M = 0.45  # fallen when the pelvis is below this ...
FALL_UPRIGHT = 0.6  # ... or uprightness (body z . world z) is below this
STUCK_FRAMES = 50  # stuck: this many consecutive fallen frames ...
STUCK_MOVE_M = 0.20  # ... while the pelvis moves less than this horizontally
APD_FRAMES = 500  # diversity window: the first 10 s at 50 Hz
JERK_WINDOW_S = 0.4
JERK_MIN_PATH_M = 0.01  # windows with less body travel are skipped (jerk undefined)
SURVIVAL_MIN = 0.90
FALL_STUCK_MAX = 0.10
SURVIVAL_KEY = "free/upright/full/survival_rate"
FALL_STUCK_KEY = "push_2.4mps/all/full/fall_stuck_rate"


def condition_name(speed: float) -> str:
    return "free" if speed == 0 else f"push_{speed:g}mps"


def fallen(pelvis_z: np.ndarray, upright: np.ndarray) -> np.ndarray:
    """(T, W) bool: pelvis below 0.45 m or uprightness below 0.6."""
    return (np.asarray(pelvis_z, np.float64) < FALL_HEIGHT_M) | (np.asarray(upright, np.float64) < FALL_UPRIGHT)


def stuck_onset(fallen_: np.ndarray, pelvis_xy: np.ndarray, frames: int = STUCK_FRAMES, radius: float = STUCK_MOVE_M):
    """(W,) int: first frame of a stuck window (``frames`` consecutive fallen frames with the pelvis xy within
    ``radius`` of the window's first frame), or T when there is none (always T when T < ``frames``)."""
    fallen_ = np.asarray(fallen_, bool)
    xy = np.asarray(pelvis_xy, np.float64)
    T, W = fallen_.shape
    n = T - frames + 1
    if n <= 0:
        return np.full(W, T)
    ok = np.ones((n, W), bool)
    moved = np.zeros((n, W))
    for k in range(frames):
        ok &= fallen_[k : n + k]
        moved = np.maximum(moved, np.linalg.norm(xy[k : n + k] - xy[:n], axis=-1))
    stuck = ok & (moved < radius)
    return np.where(stuck.any(0), stuck.argmax(0), T)


def stuck(fallen_: np.ndarray, pelvis_xy: np.ndarray, frames: int = STUCK_FRAMES, radius: float = STUCK_MOVE_M):
    """(W,) bool: the world has a stuck window."""
    return stuck_onset(fallen_, pelvis_xy, frames, radius) < np.asarray(fallen_).shape[0]


def _share(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else 0.0


def survival_rate(fallen_: np.ndarray) -> float:
    """Share of worlds that never fell."""
    return _share(~np.asarray(fallen_, bool).any(0))


def fall_stuck_rate(stuck_: np.ndarray) -> float:
    return _share(np.asarray(stuck_, bool))


def recovered_rate(fallen_: np.ndarray, stuck_: np.ndarray) -> float:
    """Share that fell at some point and are not stuck."""
    return _share(np.asarray(fallen_, bool).any(0) & ~np.asarray(stuck_, bool))


def pose_apd(body_heading: np.ndarray, frames: int = APD_FRAMES) -> float:
    """Average pairwise distance between the samples of a start over the first ``frames`` frames: the Euclidean
    distance of the heading-frame body positions divided by sqrt(B) (RMS per body), averaged over frames, the
    ordered sample pairs and the starts. ``body_heading`` is (T, S, N, B, 3); 0 with fewer than 2 samples."""
    x = np.asarray(body_heading)[:frames]
    T, S, N, B = x.shape[:4]
    if N < 2 or T == 0:
        return 0.0
    flat = x.reshape(T, S, N, B * 3)
    total = np.zeros((S,))
    for n in range(N):
        d = np.linalg.norm(flat[:, :, n : n + 1].astype(np.float64) - flat, axis=-1) / math.sqrt(B)  # (T, S, N)
        d[:, :, n] = 0.0
        total += d.mean(0).sum(-1)
    return float((total / (N * (N - 1))).mean())


def root_apd(pelvis_xy: np.ndarray, stuck_at: np.ndarray, frames: int = APD_FRAMES) -> tuple[float, int]:
    """Pelvis-xy average pairwise distance between samples over each ordered pair's common non-stuck prefix of the
    first ``frames`` frames; pairs sharing fewer than 50 frames are dropped. ``pelvis_xy`` (T, S, N, 2), ``stuck_at``
    (S, N) stuck onsets within those frames (``stuck_onset``; T for never). Returns (mean, pairs); (0.0, 0) when no
    pair qualifies."""
    xy = np.asarray(pelvis_xy)[:frames]
    T, S, N = xy.shape[:3]
    first = np.minimum(np.asarray(stuck_at), T)
    common = np.minimum(first[:, :, None], first[:, None, :])  # (S, N, N)
    keep = (common >= STUCK_FRAMES) & ~np.eye(N, dtype=bool)
    if not keep.any():
        return 0.0, 0
    per_pair = np.zeros((S, N, N))
    mask_t = np.arange(T)[:, None, None]
    for n in range(N):
        d = np.linalg.norm(xy[:, :, n : n + 1].astype(np.float64) - xy.astype(np.float64), axis=-1)  # (T, S, N)
        per_pair[:, n, :] = (d * (mask_t < common[None, :, n, :])).sum(0) / np.maximum(common[:, n, :], 1)
    return float(per_pair[keep].mean()), int(keep.sum())


def normalized_jerk(
    body_world: np.ndarray,
    dt: float = 1.0 / POLICY_HZ,
    window: int = round(JERK_WINDOW_S * POLICY_HZ),
    min_path: float = JERK_MIN_PATH_M,
) -> dict[str, float]:
    """Hogan-Sternad normalized jerk, sqrt(0.5 dur^5 / L^2 * sum |jerk|^2 dt), dur = (window - 1) dt, over
    non-overlapping ``window``-frame windows of every body of ``body_world`` (T, W, B, 3); windows whose path length L
    is below ``min_path`` are skipped. Returns mean, median (over the valid windows; 0.0 when none), valid_fraction
    and valid_windows."""
    x = np.asarray(body_world)
    n_win = x.shape[0] // window
    dur = (window - 1) * dt
    values, total = [], 0
    for i in range(n_win):
        w = x[i * window : (i + 1) * window].astype(np.float64)
        jerk = np.diff(w, n=3, axis=0) / dt**3
        length = np.linalg.norm(np.diff(w, axis=0), axis=-1).sum(0)  # (W, B)
        integral = (np.linalg.norm(jerk, axis=-1) ** 2).sum(0) * dt
        nj = np.sqrt(0.5 * dur**5 / np.maximum(length, 1e-9) ** 2 * integral)
        valid = length >= min_path
        values.append(nj[valid])
        total += valid.size
    vals = np.concatenate(values) if values else np.zeros(0)
    return {
        "mean": float(vals.mean()) if vals.size else 0.0,
        "median": float(np.median(vals)) if vals.size else 0.0,
        "valid_fraction": vals.size / total if total else 0.0,
        "valid_windows": int(vals.size),
    }


def mean_acceleration(body_world: np.ndarray, dt: float = 1.0 / POLICY_HZ) -> float:
    """Mean body acceleration magnitude (m/s^2) from second differences; 0.0 under 3 frames."""
    x = np.asarray(body_world)
    n = x.shape[0] - 2
    if n <= 0:
        return 0.0
    total = 0.0
    for t in range(n):
        a = x[t + 2].astype(np.float64) - 2 * x[t + 1].astype(np.float64) + x[t].astype(np.float64)
        total += np.linalg.norm(a, axis=-1).sum()
    return float(total / (n * x[0].shape[0] * x[0].shape[1]) / dt**2)


def _window_metrics(rec: dict, S: int, N: int, frames: int, per_start: bool) -> dict:
    z, up, xy = rec["pelvis_z"][:frames], rec["upright"][:frames], rec["pelvis_xy"][:frames]
    fell = fallen(z, up)
    first = stuck_onset(fell, xy)
    stuck_ = first < fell.shape[0]
    m = {
        "fall_stuck_rate": fall_stuck_rate(stuck_),
        "ever_fallen_rate": _share(fell.any(0)),
        "recovered_rate": recovered_rate(fell, stuck_),
        "survival_rate": survival_rate(fell),
    }
    if per_start:
        m["per_start_fall_stuck_rate"] = stuck_.reshape(S, N).mean(-1).tolist()
    return m


def _group_metrics(rec: dict, S: int, N: int, per_start: bool, feet: Sequence[int] | None) -> dict:
    T = rec["pelvis_z"].shape[0]
    out: dict[str, object] = {}
    for label, frames in (("10s", min(APD_FRAMES, T)), ("full", T)):
        for k, v in _window_metrics(rec, S, N, frames, per_start).items():
            out[f"{label}/{k}"] = v
    # APD over the first 10 s; root APD over the common non-stuck prefix.
    F = min(APD_FRAMES, T)
    if N >= 2:
        heading = rec["body_heading"][:F]
        out["10s/apd_pose_m"] = pose_apd(heading.reshape(F, S, N, *heading.shape[2:]), F)
    xy = rec["pelvis_xy"][:F]
    first = stuck_onset(fallen(rec["pelvis_z"][:F], rec["upright"][:F]), xy).reshape(S, N)
    apd, pairs = root_apd(xy.reshape(F, S, N, 2), first, F)
    out["10s/apd_root_pairs"] = pairs
    if pairs:
        out["10s/apd_root_m"] = apd
    # Smoothness over the full rollout.
    bw = rec["body_world"]
    jerk = normalized_jerk(bw)
    out["full/jerk_valid_window_fraction"] = jerk["valid_fraction"]
    if jerk["valid_windows"]:
        out["full/norm_jerk_mean"], out["full/norm_jerk_median"] = jerk["mean"], jerk["median"]
    if feet is not None:
        foot = normalized_jerk(bw[:, :, list(feet)])
        if foot["valid_windows"]:
            out["full/foot_norm_jerk_median"] = foot["median"]
    out["full/mean_accel_mps2"] = mean_acceleration(bw)
    return out


def summarize(
    record: dict[str, dict[str, np.ndarray]],
    groups: dict[str, np.ndarray],
    samples_per_start: int,
    feet: Sequence[int] | None = None,
) -> dict:
    """The flat ``{condition}/{group}/{window}/<metric>`` summary of a quality record (schema in the module
    docstring). ``feet`` are the foot indices among the B tracked bodies (None leaves the foot metric out)."""
    N = samples_per_start
    out: dict[str, object] = {}
    for cond, rec in record.items():
        for key in ("body_world", "pelvis_xy"):
            if np.asarray(rec[key]).dtype == np.float16:
                raise ValueError(f"{cond}/{key} is float16; world positions must be float32 or float64")
        for group, mask in groups.items():
            mask = np.asarray(mask, bool)
            if not mask.any():
                continue
            worlds = np.repeat(mask, N)
            sub = {k: v[:, worlds] for k, v in rec.items()}
            for k, v in _group_metrics(sub, int(mask.sum()), N, group == "all", feet).items():
                out[f"{cond}/{group}/{k}"] = v
            out[f"{cond}/{group}/starts"] = float(mask.sum())
    return out


def passes_bar(summary: dict) -> tuple[bool, dict]:
    """The Stage 2 pass bar for one seed's summary (seed averaging is the caller's): free survival of the upright
    starts >= 0.90 and the 2.4 m/s push's fall-stuck rate <= 0.10. Returns (passed, {survival_rate, fall_stuck_rate});
    a missing metric is None and fails."""
    survival, stuck_ = summary.get(SURVIVAL_KEY), summary.get(FALL_STUCK_KEY)
    ok = survival is not None and stuck_ is not None and survival >= SURVIVAL_MIN and stuck_ <= FALL_STUCK_MAX
    return bool(ok), {"survival_rate": survival, "fall_stuck_rate": stuck_}
