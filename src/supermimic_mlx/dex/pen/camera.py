# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
# Modifications Copyright 2026 the supermimic-mlx authors: ported from wuji-mjlab 5fcc711
# (src/wuji_mjlab/tasks/pen_spin/mdp/observations.py: ObjectPoseCameraModel) from torch to NumPy and MLX.
"""The pen camera of the policy observation: the bounded axis points of a biased, jittered, lagged, dropping-out pose.

Per episode a calibration bias (position U(+-8 mm) per axis, rotation U(+-0.05 rad) about a random axis); per tick a
jitter (U(+-2 mm), U(+-0.015 rad)) on the palm-frame pen pose. The policy sees the frame measured one tick earlier
(constant 1-tick lag), or during a dropout burst the frame it saw last: a Markov chain entered with probability 0.03 and
continued with 0.78 for at most 40 ticks. With the constant lag upstream's frame history reduces to two frames, which is
the recursion both versions implement: shown_t = holding_t ? shown_{t-1} : raw_{t-1}, raw_t = measure(pose_t); a world
just reset has no older frame and shows its current measurement.

CameraModel is the simulator's (NumPy, one state per world); emulate() continues the same chain in imagination (MLX)
from the memory entries cam_raw / cam_obs / cam_hold / cam_ticks / cam_bias_p / cam_bias_R (task.MEM_DIMS).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from ...rotations import mm3, so3_exp
from .task import PenCfg, axis_points


def _axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) about unit axes (N, 3) by angles (N,)."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    return np.stack((c + x * x * C, x * y * C - z * s, x * z * C + y * s,
                     y * x * C + z * s, c + y * y * C, y * z * C - x * s,
                     z * x * C - y * s, z * y * C + x * s, c + z * z * C), -1).reshape(-1, 3, 3)  # fmt: skip


def _random_rotations(rng: np.random.Generator, n: int, max_angle: float) -> np.ndarray:
    """quat_from_angle_axis(U(+-max_angle), normalized N(0, I) axis)."""
    angle = rng.uniform(-max_angle, max_angle, n)
    axis = rng.normal(size=(n, 3))
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-6)
    return _axis_angle(axis, angle)


def _bounded_points(p: np.ndarray, R: np.ndarray, cfg: PenCfg) -> np.ndarray:
    off = R[:, :, 0] * cfg.axis_radius
    pts = np.concatenate((p + off, p - off), -1)
    return (cfg.tanh_scale * np.tanh(pts / cfg.tanh_scale)).astype(np.float32)


class CameraModel:
    """The simulator's camera, one state per world: observe() once per control tick on the true palm-frame pen pose."""

    def __init__(self, num_envs: int, rng: np.random.Generator, cfg: PenCfg = PenCfg()):
        self.n, self.rng, self.cfg = num_envs, rng, cfg
        self.raw = np.zeros((num_envs, 6), np.float32)  # the last measurement (bounded axis points)
        self.obs = np.zeros((num_envs, 6), np.float32)  # the frame shown last
        self.holding = np.zeros(num_envs, bool)
        self.ticks = np.zeros(num_envs, np.int64)
        self.bias_p = np.zeros((num_envs, 3), np.float32)
        self.bias_R = np.broadcast_to(np.eye(3, dtype=np.float32), (num_envs, 3, 3)).copy()
        self.fresh = np.ones(num_envs, bool)
        self.reset(np.arange(num_envs))

    def reset(self, ids: np.ndarray) -> None:
        """A new episode: a new calibration bias, no dropout, no older frame."""
        c, k = self.cfg, len(ids)
        self.bias_p[ids] = self.rng.uniform(-c.cam_bias_pos, c.cam_bias_pos, (k, 3))
        self.bias_R[ids] = _random_rotations(self.rng, k, c.cam_bias_rot)
        self.holding[ids], self.ticks[ids], self.fresh[ids] = False, 0, True

    def measure(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Bounded axis points (N, 6) of the pose seen through the biased frame plus this tick's jitter."""
        c = self.cfg
        pm = p + self.bias_p + self.rng.uniform(-c.cam_jitter_pos, c.cam_jitter_pos, (self.n, 3))
        Rm = _random_rotations(self.rng, self.n, c.cam_jitter_rot) @ (self.bias_R @ R)
        return _bounded_points(pm, Rm, c)

    def observe(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """One tick: the camera's observation (N, 6) of the true pose p (N, 3), R (N, 3, 3) in the palm frame."""
        c = self.cfg
        raw = self.measure(p, R)
        roll = self.rng.random(self.n)
        holding = np.where(self.holding, (roll < c.cam_dropout_continue) & (self.ticks < c.cam_dropout_max),
                           roll < c.cam_dropout_enter)  # fmt: skip
        shown = np.where(holding[:, None], self.obs, self.raw)
        shown[self.fresh] = raw[self.fresh]
        self.ticks = np.where(holding, self.ticks + 1, 0)
        self.holding, self.raw, self.obs = holding, raw, shown
        self.fresh[:] = False
        return shown.copy()

    def state(self) -> dict:
        """The camera's memory entries (task.MEM_DIMS), for imagination to continue the chain."""
        return dict(cam_raw=self.raw.copy(), cam_obs=self.obs.copy(), cam_hold=self.holding.astype(np.float32),
                    cam_ticks=self.ticks.astype(np.float32), cam_bias_p=self.bias_p.copy(), cam_bias_R=self.bias_R.copy())  # fmt: skip


def emulate(mem: dict, p: mx.array, R: mx.array, key: mx.array, cfg: PenCfg = PenCfg()):
    """The camera tick in imagination: (the observation (..., 6), the memory with the camera entries advanced), with the
    simulator's distribution (CameraModel) on the imagined palm-frame pose p (..., 3), R (..., 3, 3)."""
    kr, kp, ka, kx = mx.random.split(key, 4)
    n = p.shape[:-1]
    roll = mx.random.uniform(shape=n, key=kr)
    holding = mx.where(mem["cam_hold"] > 0.5, (roll < cfg.cam_dropout_continue) & (mem["cam_ticks"] < cfg.cam_dropout_max),
                       roll < cfg.cam_dropout_enter)  # fmt: skip
    shown = mx.where(holding[..., None], mem["cam_obs"], mem["cam_raw"])
    pm = p + mem["cam_bias_p"] + mx.random.uniform(-cfg.cam_jitter_pos, cfg.cam_jitter_pos, n + (3,), key=kp)
    axis = mx.random.normal(n + (3,), key=kx)
    axis = axis / mx.maximum(mx.linalg.norm(axis, axis=-1, keepdims=True), 1e-6)
    angle = mx.random.uniform(-cfg.cam_jitter_rot, cfg.cam_jitter_rot, n + (1,), key=ka)
    Rm = mm3(so3_exp(axis * angle), mm3(mem["cam_bias_R"], R))
    raw = axis_points(pm, Rm, cfg.axis_radius, cfg.tanh_scale).reshape(n + (6,))
    out = dict(mem)
    out.update(cam_raw=raw, cam_obs=shown, cam_hold=holding.astype(mx.float32),
               cam_ticks=mx.where(holding, mem["cam_ticks"] + 1, 0.0))  # fmt: skip
    return shown, out
