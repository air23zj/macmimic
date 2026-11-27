# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
# Modifications Copyright 2026 the supermimic-mlx authors: the environment of wuji-mjlab 5fcc711's pen spin
# (src/wuji_mjlab/tasks/pen_spin/pen_spin_env_cfg.py, config/wuji_hand2/env_cfgs.py, with Dex-Supermimic's play
# termination of its tasks/pen_spin copy) stepped in mjlab 1.6.0's order (envs/manager_based_rl_env.py; Copyright
# 2025, The mjlab Developers), from torch / mjlab managers to mujoco.batch, NumPy events and the MLX task model.
"""The batched Hand 2 pen-spin environment: mujoco.batch physics, the pen events (supermimic_mlx.dex.pen.events), the
camera (pen.camera) and the MLX task model (pen.task), stepped in mjlab's order.

One control step for every world (age: control steps since the world's reset, before this step):

    freeze = events.freeze(level step, age)                                   the action mask (3 joints, curriculum)
    target, c = controller(action, c1, q_ref, bias, frozen joints held at the last executed target)
    4 substeps of 5 ms (stage NONE: derived fields stay one substep stale, as mjlab's terms read them); the state at
      the last substep's start is kept as x_pose (3 substeps, a copy, 1 substep: bit-identical to 4)
    x1, collision labels (finger_collision found slots), actuator forces
    reward, drops (5 cm / 60 deg; play: 0.20 m only) on x_pose; reference_end; unstable; time-out (60 s)
    memory: EMA, action history, executed target, overcurrent charge, clip time + 1, age + 1, the freeze
    events.disturb(level step, age + 1): pen pulses and fingertip bumps into xfrc_applied (they act next step)
    events.report_failures(...) (every step), resets of the finished worlds onto sampled start frames (clip time =
      start + 1: the reset's command update), the camera tick on the post-reset pose, the 155-value observation

"Level step" is the common step counter of the last step that reset any world (upstream's events read the curriculum
computed at the last reset). The policy input is that single observation (no history). Unstable worlds (non-finite
state, the pen beyond 3 m or 80 m/s, a joint beyond 80 rad/s, or a world MuJoCo itself reset after a bad value, seen
by its clock) are terminated, reset and marked invalid.

Modes: "train" (the curriculum follows the step counter, from 0), "trained" (the counter starts at max_common_steps:
the checkpoint's level; 0 for the release's 20,064 steps), "final" (curriculum 1.0), "play" (Dex-Supermimic's play
config: no randomization, disturbances, freeze or observation noise, the true pen pose instead of the camera, a
uniform clip from frame 0 after a 1 s hold, and of the drops only the 0.20 m position error).

Each step returns one replay record per world (replay_fields() gives shapes and dtypes): the pre-step state x, memory
m (task.flatten_memory) and observation hist; the raw action, the executed joint target u (ctrl: bias subtracted,
frozen joints held) and the controller's new EMA c; x1, push (state change after x1 other than a reset: none for the
pen), the 15 collision labels, the reward, terminated (drops and unstable), done (also reference_end and time-out),
valid, the wrench acting during the step's physics (the robot entity's 28 bodies then the pen, world frame, (174,)),
the actuator forces of the step's last substep (tau, (20,): what the reward and the overcurrent charge read), the
reference frame the step was rewarded on (ref, a flat ClipStore frame id) and the palm pose aux (12). And an info
dict: ended, reward, level, unstable, the tracking errors of every world (pos_err m, shaft_err rad, on x_pose: upstream's
metrics), x_pose and tau; for the ended episodes episode_goals (1 = clip completed:
reference_end), episode_len and drops (terminated), counted as upstream's evaluator counts them (a world can count
both on one step).

Not as upstream's evaluator (data/third_party/ref_eval/pen_eval.py, auto_reset off): this environment resets as mjlab's
auto-reset does (training's order), so the start sampler folds its outcomes one step later and reads an ended
episode's last bin one frame earlier, and the camera rolls its dropout chain on the reset tick (one-tick shift of a
dropout burst); the random streams are NumPy's / MLX's.
"""

from __future__ import annotations

import dataclasses
import math
import os

import mlx.core as mx
import numpy as np
from mujoco.batch import Batch

from .. import assets as A
from .. import scene as S
from ..sim import _quat_to_mat
from .camera import CameraModel
from .clips import ClipStore, load_recipe
from .events import PenEvents, PenEventsCfg, Starts
from .task import MEM_DIM, NJ, PenCfg, PenReference, PenTask, flatten_memory

MODES = ("train", "trained", "final", "play")
TASK = "hand2-pen-spin"
PLAY_CFG = dataclasses.replace(PenCfg(), max_pos_error=0.20, max_shaft_deg=math.inf)


def palm_state(task: PenTask, qpos: np.ndarray, qvel: np.ndarray, palm_p: np.ndarray, palm_R: np.ndarray) -> np.ndarray:
    """(N, 58) palm-frame states (q, qd, the pen's p, R, v, w) from MuJoCo qpos / qvel and the palm's world pose."""
    RpT = np.swapaxes(palm_R, -1, -2)
    a, d = task.pen_qadr, task.pen_dadr
    quat = qpos[:, a + 3 : a + 7]
    with np.errstate(invalid="ignore", divide="ignore"):
        quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    R = RpT @ _quat_to_mat(quat)
    p = np.einsum("nij,nj->ni", RpT, qpos[:, a : a + 3] - palm_p)
    v = np.einsum("nij,nj->ni", RpT, qvel[:, d : d + 3])
    w = np.einsum("nij,nj->ni", R, qvel[:, d + 3 : d + 6])  # body-frame angular velocity -> palm frame
    return np.concatenate((qpos[:, task.qadr], qvel[:, task.dadr], p, R.reshape(-1, 9), v, w), -1).astype(np.float32)


class PenEnv:
    task_name = TASK

    def __init__(self, num_envs: int, seed: int = 0, randomize: bool = True, mode: str = "train", recipe: str = "03",
                 nthread: int | None = None, max_common_steps: int = 20064):  # fmt: skip
        """randomize=False: no startup randomization, disturbances, freeze or reset noise, and play's start sampler
        (forced in play mode). max_common_steps: the common steps of the run whose level "trained" evaluates."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.N, self.mode = num_envs, mode
        self.play = mode == "play"
        self.rng = np.random.default_rng(seed)
        self.model = m = S.build_model(TASK)
        self.decimation = S.PEN_DECIMATION
        self.physics_dt = float(m.opt.timestep)
        cfg = PLAY_CFG if self.play else PenCfg()
        self.task = PenTask(m, cfg, decimation=self.decimation)
        self.store = ClipStore(load_recipe(recipe), A.PEN_MOUNT_POS, A.PEN_MOUNT_QUAT)
        self.ref = PenReference(self.store)
        nthread = nthread if nthread is not None else int(os.environ.get("SIM_THREADS", os.cpu_count() or 8))
        self.batch = b = Batch(m, num_envs, nthread=min(nthread, max(1, num_envs // 8)))
        self.qpos, self.qvel, self.ctrl, self.time = b.bind("qpos"), b.bind("qvel"), b.bind("ctrl"), b.bind("time")
        self.sensordata, self.actuator_force = b.bind("sensordata"), b.bind("actuator_force")
        ecfg = PenEventsCfg(physics_dt=self.physics_dt, decimation=self.decimation)
        self.events = ev = PenEvents(m, b, num_envs, self.rng, self.store, ecfg, randomize=randomize and not self.play,
                                     task_cfg=cfg)  # fmt: skip
        ev.startup()
        self.xi = ev.context().astype(np.float32)  # (N, 46) simulator context
        self.bias = ev.encoder_bias().astype(np.float32)
        self.limits = ev.effort_limits().astype(np.float32)
        self.limits_mx = mx.array(self.limits)
        self.palm_p = np.broadcast_to(np.asarray(A.PEN_MOUNT_POS, np.float64), (num_envs, 3)).copy()
        qm = np.asarray(A.PEN_MOUNT_QUAT, np.float64)
        self.palm_R = np.broadcast_to(_quat_to_mat(qm / np.linalg.norm(qm)), (num_envs, 3, 3)).copy()
        self.aux = np.concatenate((self.palm_p, self.palm_R.reshape(-1, 9)), -1).astype(np.float32)
        self.camera = None if self.play else CameraModel(num_envs, np.random.default_rng(seed + 31), cfg)
        self.key = mx.random.key(seed + 99)
        self.step_counter = {"train": 0, "trained": max_common_steps, "final": ecfg.curriculum_total_steps + 1,
                             "play": 0}[mode]  # fmt: skip
        self._level_step = self.step_counter
        self.age = np.zeros(num_envs, np.int64)
        self._control = mx.compile(self._controller)
        self._post = mx.compile(self._post_physics)
        self._obs = mx.compile(self._observe_play if self.play else self._observe)
        self.mem = self.hist = None
        self.reset_all()

    # -------------------------------------------------------------- state
    @property
    def level(self) -> float:
        """The curriculum level the events act at (0 without randomization)."""
        return self.events.level(self._level_step) if self.events.randomize else 0.0

    def state(self) -> np.ndarray:
        """(N, 58) palm-frame states of the current MuJoCo state."""
        return palm_state(self.task, self.qpos, self.qvel, self.palm_p, self.palm_R)

    def obs_history(self) -> mx.array:
        """(N, 155): the policy input, one observation (PenTask.flatten_history is the identity)."""
        return self.hist

    def replay_fields(self) -> dict:
        """{record field: (per-world shape, dtype)} of step()'s record."""
        f32, b = np.float32, np.bool_
        return {"x": ((58,), f32), "x1": ((58,), f32), "push": ((58,), f32), "u": ((NJ,), f32), "c": ((NJ,), f32),
                "action": ((NJ,), f32), "m": ((MEM_DIM,), f32), "aux": ((12,), f32), "hist": ((155,), f32),
                "contact": ((self.task.num_contacts,), f32), "reward": ((), f32), "terminated": ((), b), "done": ((), b),
                "valid": ((), b), "wrench": ((len(self.events.ix.wrench_bodies) * 6,), f32), "tau": ((NJ,), f32),
                "ref": ((), np.int32)}  # fmt: skip

    # -------------------------------------------------------------- compiled MLX parts of a step
    def _controller(self, action, mem, frozen):
        ref = self.ref.lookup(mem["time"], mem["start"], mem["length"])
        return self.task.controller(action, mem["c1"], ref["q"], mem["bias"], frozen=frozen, held=mem["held"])

    def _post_physics(self, x_pose, x1, mem, action, target, c, contact, tau, limits):
        task = self.task
        ref1 = self.ref.lookup(mem["time"], mem["start"], mem["length"])
        r, _ = task.reward(x_pose, x1, ref1, mem, action, tau, contact, limits)
        e, cos = task.tracking_errors(x_pose, ref1)
        nxt = task.advance(mem, action, target, c, tau, limits)
        return r, task.terminated(x_pose, ref1), task.reference_end(mem), e, cos, ref1["frame"], nxt

    def _observe(self, x, mem, cam, key):
        ref = self.ref.lookup(mem["time"], mem["start"], mem["length"])
        return self.task.actor_obs(x, ref, mem, cam, key)

    def _observe_play(self, x, mem):
        """Play: the true pen pose (bounded axis points), no noise; returns the observation and those points."""
        ref = self.ref.lookup(mem["time"], mem["start"], mem["length"])
        pts = self.task.axis_points(x[:, 40:43], x[:, 43:52].reshape(-1, 3, 3), bounded=True).reshape(-1, 6)
        return self.task.actor_obs(x, ref, mem, pts), pts

    # -------------------------------------------------------------- episodes
    def _reset_worlds(self, mem: dict, ids: np.ndarray, starts: Starts | None = None) -> dict:
        """Reset worlds ids onto their start frames (sampled unless given) at the current step's level; returns the
        memory with their rows fresh: clip time (start + 1, the reset's command update), clip, this world's encoder
        bias and force limits."""
        self._level_step = self.step_counter
        ev = self.events
        res = ev.reset(ids, ev.sample_starts(ids) if starts is None else starts, self._level_step)
        self.age[ids] = 0
        if self.camera is not None:
            self.camera.reset(ids)
        fresh = {k: np.array(v) for k, v in self.task.reset_memory(len(ids)).items()}
        fresh.update(time=res["time"] + 1, start=res["start"], length=res["length"], bias=self.bias[ids],
                     limits=self.limits[ids])  # fmt: skip
        out = dict(mem)
        for k, v in fresh.items():
            full = np.array(mem[k])
            full[ids] = v
            out[k] = mx.array(full)
        assert np.array_equal(np.array(out["limits"]), self.limits) and np.array_equal(np.array(out["bias"]), self.bias)
        return out

    def _observe_all(self, mem: dict, x: np.ndarray) -> None:
        """The camera tick and the observation of the current (post-reset) states x."""
        xm = mx.array(x)
        if self.play:
            obs, pts = self._obs(xm, mem)
            mem = dict(mem, cam_raw=pts, cam_obs=pts)
        else:
            pts = self.camera.observe(x[:, 40:43].astype(np.float64), x[:, 43:52].reshape(-1, 3, 3).astype(np.float64))
            mem = dict(mem, **{k: mx.array(v.astype(np.float32)) for k, v in self.camera.state().items()})
            self.key, k = mx.random.split(self.key)
            obs = self._obs(xm, mem, mx.array(pts), k)
        self.mem, self.hist = mem, obs

    def reset_all(self, starts: Starts | None = None) -> None:
        """Reset every world (env.reset()): onto `starts` (in world order) if given, else sampled."""
        ids = np.arange(self.N)
        self.mem = self._reset_worlds(self.task.reset_memory(self.N), ids, starts)
        self._observe_all(self.mem, self.state())

    def step(self, action) -> tuple[dict, dict]:
        """One control step of every world with raw actions (N, 20) in [-1, 1]; returns (replay record, info)."""
        task, ev, N = self.task, self.events, self.N
        action = action if isinstance(action, mx.array) else mx.array(np.asarray(action, np.float32))
        mem0, hist0 = self.mem, self.hist
        x = self.state()
        freeze = ev.freeze(self._level_step, self.age)
        target, c = self._control(action, mem0, mx.array(freeze.applied))
        u = np.array(target)
        wrench = ev.xfrc[:, ev.ix.wrench_bodies].reshape(N, -1).astype(np.float32)  # acting during this physics
        self.ctrl[:] = u
        clock = self.time + self.decimation * self.physics_dt
        self.batch.step(nstep=self.decimation - 1)  # stage NONE
        q_stale, qd_stale = self.qpos.copy(), self.qvel.copy()
        self.batch.step(nstep=1)
        self.step_counter += 1
        self.age += 1
        x1 = self.state()
        x_pose = palm_state(task, q_stale, qd_stale, self.palm_p, self.palm_R)
        contact = task.contacts_from_sensors(self.sensordata)
        tau = self.actuator_force.astype(np.float32)
        # MuJoCo resets a world to its defaults after a bad (NaN or > 1e10) value; its clock then runs behind
        unstable = task.unstable(self.qpos, self.qvel) | (np.abs(self.time - clock) > 1e-9) | ~np.isfinite(x).all(-1)
        r, drop, ref_end, err, cos, frame, mem = self._post(mx.array(x_pose), mx.array(x1), mem0, action, target, c,
                                                           mx.array(contact), mx.array(tau), self.limits_mx)  # fmt: skip
        mem["frozen"], mem["freeze_left"] = mx.array(freeze.frozen.astype(np.float32)), mx.array(freeze.freeze_left.astype(np.float32))  # fmt: skip
        reward, drop, ref_end = np.array(r), np.array(drop), np.array(ref_end)
        terminated = drop | unstable
        done = terminated | ref_end | (self.age >= task.max_episode_length)
        valid = ~unstable & np.isfinite(x1).all(-1) & np.isfinite(reward)
        ev.disturb(self._level_step, self.age)
        ids = np.flatnonzero(done)
        scored = ids[~unstable[ids]]  # an unstable episode has no outcome
        ev.report_failures(scored, ev.start_time[scored] + self.age[scored], drop[scored])
        info = {"ended": len(ids), "reward": float(np.nanmean(reward)) if valid.any() else math.nan, "level": self.level,
                "unstable": int(unstable.sum()), "pos_err": np.array(err), "shaft_err": np.arccos(np.clip(np.array(cos), -1.0, 1.0)),
                "x_pose": x_pose, "tau": tau}  # fmt: skip
        if len(ids):
            info.update(
                episode_goals=ref_end[ids].astype(np.int64), episode_len=self.age[ids].copy(), drops=terminated[ids]
            )
            mem = self._reset_worlds(mem, ids)
            info["level"] = self.level
        xn = self.state()
        self._observe_all(mem, xn)
        rec = dict(x=x, x1=x1, push=np.where(done[:, None], 0.0, xn - x1).astype(np.float32), u=u, c=np.array(c),
                   action=np.array(action), m=np.array(flatten_memory(mem0)), aux=self.aux, hist=np.array(hist0),
                   contact=contact, reward=reward, terminated=terminated, done=done, valid=valid, wrench=wrench,
                   tau=tau, ref=np.array(frame).astype(np.int32))  # fmt: skip
        return rec, info
