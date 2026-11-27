# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
# Modifications Copyright 2026 the supermimic-mlx authors: ported from wuji-mjlab 5fcc711
# (src/wuji_mjlab/tasks/pen_spin/tooling/recipe.py, tooling/clip_store.py, mdp/commands.py: SingleHandTrackingReader,
# _configure_fixed_wrist_reference, _configure_adaptive_sampling_bins, object_velocity_from_pose) from torch to NumPy.
"""Wuji's pen-spin clips, rebased onto the fixed Hand 2 wrist mount, as flat per-frame arrays.

Clips come from tools/download_dex_assets.sh (data/dex/pen_spin/): clips/<group>/clip_NNN.npz and recipe/<name>.json.
A clip is a retargeted human pen spin: reference joint angles, the wrist and pen poses in the world and 21 hand link
positions. The wrist moved in the demonstration; here it is bolted to one pose, so the pen is re-expressed relative
to the wrist and placed on the mount, and its velocities are finite differences of that pose.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
PEN_DIR = Path(os.environ.get("SUPERMIMIC_DATA", REPO / "data")) / "dex" / "pen_spin"
CLIP_DT = 0.02  # every group's index.json frame_dt: one clip frame per 50 Hz control step
_RECIPE_SCHEMA = "wuji_pen_spin_recipe:1"


def load_recipe(name: str = "03") -> list[str]:
    """The clip ids ("<group>/<clip>") a recipe selects, in catalog order; `name` is its file stem or numeric prefix."""
    recipes = PEN_DIR / "recipe"
    path = recipes / f"{name}.json"
    if not path.exists():
        matches = sorted(recipes.glob(f"{name}_*.json"))
        if len(matches) != 1:
            raise FileNotFoundError(f"no unique pen-spin recipe {name!r} in {recipes}")
        path = matches[0]
    recipe = json.loads(path.read_text())
    if recipe.get("schema") != _RECIPE_SCHEMA:
        raise ValueError(f"{path}: schema must be {_RECIPE_SCHEMA!r}")
    groups, clips, excluded = recipe.get("groups"), recipe.get("clips"), recipe.get("exclude_clips")
    if groups is None and clips is None:
        raise ValueError(f"{path}: recipe must select groups or clips")
    if clips is not None and excluded is not None:
        raise ValueError(f"{path}: clips and exclude_clips are mutually exclusive")
    catalog = []
    for group_dir in sorted(p for p in (PEN_DIR / "clips").iterdir() if p.is_dir()):
        index = json.loads((group_dir / "index.json").read_text())
        catalog += [(index["group_id"], f"{index['group_id']}/{c['clip_id']}") for c in index["clips"]]
    known = {cid for _, cid in catalog}
    for requested, what in ((clips, "clip"), (excluded, "excluded clip")):
        if requested and not set(requested) <= known:
            raise ValueError(f"{path}: unknown {what} IDs: {sorted(set(requested) - known)}")
    if groups and not set(groups) <= {g for g, _ in catalog}:
        raise ValueError(f"{path}: unknown group IDs: {sorted(set(groups) - {g for g, _ in catalog})}")
    ids = [
        cid
        for g, cid in catalog
        if (groups is None or g in groups)
        and (clips is None or cid in clips)
        and (excluded is None or cid not in excluded)
    ]
    if not ids:
        raise ValueError(f"{path}: recipe resolved to zero clips")
    return ids


# Quaternions are (w, x, y, z), as in the clips and in MuJoCo.
def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_inv(q: np.ndarray) -> np.ndarray:
    return q * np.array([1, -1, -1, -1], q.dtype) / np.maximum((q * q).sum(-1, keepdims=True), 1e-9)


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[..., 1:]
    t = 2 * np.cross(xyz, v)
    return v + q[..., :1] * t + np.cross(xyz, t)


def _unit(q: np.ndarray, what: str) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError(f"{what} contains a zero-length quaternion")
    return q / norm


def _diff(value: np.ndarray, dt: float) -> np.ndarray:
    """Forward differences; the last frame repeats the one before it."""
    out = np.zeros_like(value)
    if len(value) > 1:
        out[:-1] = (value[1:] - value[:-1]) / dt
        out[-1] = out[-2]
    return out


def _angular_velocity(quat: np.ndarray, dt: float) -> np.ndarray:
    """World angular velocity from forward differences of a unit-quaternion sequence (last frame repeats)."""
    out = np.zeros((len(quat), 3), quat.dtype)
    if len(quat) > 1:
        delta = _unit(_quat_mul(quat[1:], _quat_inv(quat[:-1])), "object_delta_quat")
        delta = np.where(delta[:, :1] < 0, -delta, delta)
        sin_half = np.linalg.norm(delta[:, 1:], axis=-1)
        axis = delta[:, 1:] / np.maximum(sin_half, 1e-8)[:, None]
        step = axis * (2 * np.arctan2(sin_half, np.clip(delta[:, 0], -1, 1)) / dt)[:, None]
        out[:-1], out[-1] = step, step[-1]
    return out


class ClipStore:
    """All frames of the given clips, concatenated, with the pen placed on the fixed wrist mount.

    qpos/qvel are the reference joint angles and their forward differences; pen_* are the pen pose and world
    velocities after rebasing; link_pos are the 21 hand link positions in the wrist frame (as in the clips' wrist-local
    reference, so unaffected by the mount). clip_start/clip_len index clips into the flat arrays.
    """

    def __init__(self, clip_ids: list[str], mount_pos: np.ndarray, mount_quat: np.ndarray) -> None:
        mount_pos = np.asarray(mount_pos, np.float32)
        mount_quat = np.asarray(mount_quat, np.float32)
        if (
            mount_pos.shape != (3,)
            or mount_quat.shape != (4,)
            or not (np.isfinite(mount_pos).all() and np.isfinite(mount_quat).all())
        ):
            raise ValueError("the wrist mount must be a finite position (3,) and quaternion (4,)")
        mount_quat = _unit(mount_quat, "the wrist mount")
        fields: dict[str, list[np.ndarray]] = {
            k: [] for k in ("qpos", "qvel", "pen_pos", "pen_quat", "pen_lin_vel", "pen_ang_vel", "link_pos")
        }
        lengths = []
        for cid in clip_ids:
            with np.load(PEN_DIR / "clips" / f"{cid}.npz", allow_pickle=False) as d:
                qpos, wrist, pen, link_w = (
                    np.asarray(d[k], np.float32)
                    for k in ("reference_qpos", "wrist_pose_w", "object_pose_w", "link_pos_w")
                )
            n = len(qpos)
            for name, v, shape in (
                ("reference_qpos", qpos, (n, 20)),
                ("wrist_pose_w", wrist, (n, 7)),
                ("object_pose_w", pen, (n, 7)),
                ("link_pos_w", link_w, (n, 21, 3)),
            ):
                if v.shape != shape or not np.isfinite(v).all():
                    raise ValueError(f"{name} in clip {cid!r} must be finite with shape {shape}, got {v.shape}")
            wrist_quat, pen_quat = (
                _unit(wrist[:, 3:], f"wrist_pose_w in {cid!r}"),
                _unit(pen[:, 3:], f"object_pose_w in {cid!r}"),
            )
            inv = _quat_inv(wrist_quat)
            local_pos = _quat_apply(inv, pen[:, :3] - wrist[:, :3])  # the pen in the demonstrated wrist's frame
            local_quat = _quat_mul(inv, pen_quat)
            link_local = _quat_apply(inv[:, None], link_w - wrist[:, None, :3])
            pos = mount_pos + _quat_apply(mount_quat, local_pos)  # ... placed on the fixed mount
            quat = _quat_mul(mount_quat, local_quat)
            fields["qpos"].append(qpos)
            fields["qvel"].append(_diff(qpos, CLIP_DT))
            fields["pen_pos"].append(pos)
            fields["pen_quat"].append(quat)
            fields["pen_lin_vel"].append(_diff(pos, CLIP_DT))
            fields["pen_ang_vel"].append(_angular_velocity(quat, CLIP_DT))
            fields["link_pos"].append(link_local)
            lengths.append(n)
        for k, v in fields.items():
            setattr(self, k, np.concatenate(v).astype(np.float32))
        self.clip_len = np.array(lengths, np.int64)
        self.clip_start = np.concatenate([[0], np.cumsum(self.clip_len)[:-1]]).astype(np.int64)

    def index(self, clip: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Global frame ids of frame t of each clip; t is clamped to the clip's last frame (and to 0)."""
        clip = np.asarray(clip)
        return self.clip_start[clip] + np.clip(t, 0, self.clip_len[clip] - 1)

    def bins(self, bin_frames: int = 25) -> tuple[np.ndarray, np.ndarray]:
        """Start-frame bins of every clip for adaptive sampling: (clip of each bin, its first frame).

        A clip of L frames has L-1 possible start frames (at least one), cut into bins of `bin_frames`.
        """
        counts = -(-np.maximum(self.clip_len - 1, 1) // bin_frames)
        clip = np.repeat(np.arange(len(self.clip_len)), counts)
        first = np.arange(len(clip)) - np.repeat(np.cumsum(counts) - counts, counts)
        return clip.astype(np.int64), (first * bin_frames).astype(np.int64)
