# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
# Modifications Copyright 2026 the supermimic-mlx authors: ported from wuji-mjlab 5fcc711
# (src/wuji_mjlab/tasks/pen_spin/mdp/actions.py, observations.py, rewards.py, terminations.py, commands.py,
# pen_spin_env_cfg.py, config/wuji_hand2/env_cfgs.py), with mjlab 1.6.0's step order (envs/manager_based_rl_env.py),
# from torch / mjlab managers to one MLX model.
"""The Hand 2 pen-spin task as one differentiable MLX model, shared by the simulator and imagination.

The task tracks a retargeted human pen spin frame by frame: the policy adds an EMA-smoothed residual to the clip's joint
angles, and is rewarded for the pen's position and shaft direction, the hand's link positions and joint angles, smooth
actions and low (and not sustained) torque. Per control step, in mjlab's order (the reference frame `ref1` is the one
the observation showed, i.e. at the memory's clip time before this step's advance):

    target, c = controller(action, c1, q_ref, bias[, frozen joints held at the last executed target])
    physics (simulator or world model) -> x1; mjlab's terms read the pose of the last substep's start (x_pose)
    terminated = pen position error > 5 cm or shaft angle >= 60 deg (x_pose);  reference_end = time + 1 >= length
    reward = sum_k w_k r_k(x_pose, x1, ref1, memory, action, torque, collision) * dt  (the overcurrent charge updates)
    advance: c1 <- c, raw-action history, last executed target, charge, clip time and episode age
    resets, the reference at the advanced time, the camera tick, observation

State x is the 58-dim palm-frame state of the reorient port (supermimic_mlx.dex.mdp: q 20, qd 20, the pen's p 3, R 9,
v 3, w 3; the pen is the free body object/cube). The palm sits on the fixed wrist mount, so the palm frame is upstream's
"wrist-local" frame and the clips' wrist-local link positions are palm-frame positions. Memory is a dict of arrays laid
out by MEM_DIMS (flatten_memory / unflatten_memory); clip time, start and length index the flat ClipStore frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mujoco
import numpy as np

from ...rotations import quat_to_mat, sum_last
from .. import assets as A
from ..kinematics import HandKinematics
from ..scene import PEN_DECIMATION
from .clips import ClipStore

NJ = 20
PEN_JOINT = "object/cube_freejoint"
# the 21 tracked links (RIGHT_HAND_LINK_NAMES): the palm, then each finger's link1..link4
LINK_NAMES = ("right_palm_link",) + tuple(f"right_finger{f}_link{k}" for f in range(1, 6) for k in range(1, 5))


@dataclass(frozen=True)
class PenCfg:
    # controller (SingleHandResidualEMAAction; the freeze is the action mask of env_cfgs.py, scaled by the curriculum)
    action_scale: float = 0.5
    residual_clip: float = 0.6
    ema_alpha: float = 0.5
    freeze_prob: float = 0.06  # per step, x curriculum
    freeze_joints: int = 3
    freeze_min_steps: int = 1
    freeze_max_steps: int = 5  # at curriculum 1: round(1 + 4 x curriculum)
    # observations (pen_spin_env_cfg.py); the camera lags a constant 1 tick (camera.py)
    axis_radius: float = 0.10
    tanh_scale: float = 0.15
    joint_pos_noise: float = 0.015
    joint_vel_noise: float = 0.05  # added before the scale
    joint_vel_scale: float = 0.25
    cam_bias_pos: float = 0.008
    cam_bias_rot: float = 0.05
    cam_jitter_pos: float = 0.002
    cam_jitter_rot: float = 0.015
    cam_dropout_enter: float = 0.03
    cam_dropout_continue: float = 0.78
    cam_dropout_max: int = 40
    # rewards (env_cfgs.py, rewards.py): weight and Gaussian scale of each term
    w_object_pos: float = 2.0
    sigma_object_pos: float = 0.05
    w_object_rot: float = 8.0
    sigma_object_rot: float = 0.04
    w_link_pos: float = 1.0
    sigma_link_pos: float = 0.025
    w_joint_pos: float = 1.0
    sigma_joint_pos: float = 0.1
    w_action_rate: float = -0.1
    w_torque: float = -1.0
    w_overcurrent: float = -4.0
    charge_s: float = 1.0
    leak_s: float = 2.0
    overcurrent_threshold: float = 0.8
    w_finger_collision: float = -1.0
    # terminations (env_cfgs.py, terminations.py); soft ones for imagination
    max_pos_error: float = 0.05
    max_shaft_deg: float = 60.0
    unstable_pos: float = 3.0
    unstable_vel: float = 80.0
    soft_pos_temp: float = 0.002
    soft_shaft_temp: float = 0.02
    episode_length_s: float = 60.0


# ------------------------------------------------------------------ memory layout
MEM_DIMS = {
    "c1": (NJ,),  # the controller's EMA of the residual
    "a1": (NJ,),  # the last raw action (the policy's last_action), then the one before it
    "a2": (NJ,),
    "held": (NJ,),  # the last executed joint target (a freeze holds it)
    "frozen": (NJ,),  # the freeze mask and its remaining steps (set by the events / the emulated freeze)
    "freeze_left": (),
    "charge": (NJ,),  # the overcurrent integrator
    "time": (),  # clip time step (negative while holding the first frame), clip start (flat frame id), clip length
    "start": (),
    "length": (),
    "age": (),  # control steps since the reset
    "bias": (NJ,),  # this world's encoder bias and actuator force limits
    "limits": (NJ,),
    "cam_raw": (6,),  # the camera: its last measurement, the frame it shows, the dropout state, the episode's bias
    "cam_obs": (6,),
    "cam_hold": (),
    "cam_ticks": (),
    "cam_bias_p": (3,),
    "cam_bias_R": (3, 3),
}
MEM_KEYS = tuple(MEM_DIMS)
MEM_DIM = sum(math.prod(s) for s in MEM_DIMS.values())


def flatten_memory(mem: dict) -> mx.array:
    """Memory dict -> (..., MEM_DIM), in MEM_KEYS order."""
    n = mem["c1"].shape[:-1]
    return mx.concatenate([mem[k].reshape(n + (math.prod(s),)) for k, s in MEM_DIMS.items()], -1)


def unflatten_memory(x: mx.array) -> dict:
    n, out, i = x.shape[:-1], {}, 0
    for k, s in MEM_DIMS.items():
        size = math.prod(s)
        out[k] = x[..., i : i + size].reshape(n + s)
        i += size
    return out


def axis_points(p: mx.array, R: mx.array, radius: float, scale: float | None = None) -> mx.array:
    """The two shaft points p +- radius R[:, 0] (..., 2, 3): position and shaft direction, not the roll about the shaft;
    bounded (scale given): scale tanh(P / scale), as the policy sees them."""
    off = R[..., :, 0] * radius
    pts = mx.stack((p + off, p - off), -2)
    return pts if scale is None else scale * mx.tanh(pts / scale)


def _norm(v: mx.array) -> mx.array:
    return mx.sqrt(sum_last(v * v) + 1e-12)  # finite gradient at a zero error


# ------------------------------------------------------------------ the reference
class PenReference:
    """The clip frames as MLX arrays in the palm frame, looked up per world from its clip time (SingleHandTrackingCommand:
    frame = start + clamp(time, 0, length - 1); while time < 0 the first frame is held with zero velocities)."""

    def __init__(self, store: ClipStore, mount_pos=A.PEN_MOUNT_POS, mount_quat=A.PEN_MOUNT_QUAT):
        qm = np.asarray(mount_quat, np.float64)
        w, x, y, z = qm / np.linalg.norm(qm)
        Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                       [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                       [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip
        pen_R = np.array(quat_to_mat(mx.array(store.pen_quat)), np.float64)
        to32 = lambda a: mx.array(np.asarray(a, np.float32))  # noqa: E731
        self.q, self.qd, self.links = to32(store.qpos), to32(store.qvel), to32(store.link_pos)
        self.p = to32((store.pen_pos - np.asarray(mount_pos, np.float64)) @ Rm)  # row vectors: Rm^T (x - mount)
        self.R = to32(np.einsum("ji,njk->nik", Rm, pen_R))
        self.v, self.w = to32(store.pen_lin_vel @ Rm), to32(store.pen_ang_vel @ Rm)

    @staticmethod
    def frames(time: mx.array, start: mx.array, length: mx.array) -> mx.array:
        """Flat frame ids (int32) of each world's clip time."""
        return (start + mx.clip(time, 0, length - 1)).astype(mx.int32)

    def lookup(self, time: mx.array, start: mx.array, length: mx.array) -> dict:
        """The reference of each world: frame id, joint angles / velocities, pen pose and velocities, link positions."""
        f = self.frames(time, start, length)
        moving = (time >= 0).astype(mx.float32)[..., None]
        return dict(frame=f, q=self.q[f], qd=self.qd[f] * moving, p=self.p[f], R=self.R[f], v=self.v[f] * moving,
                    w=self.w[f] * moving, links=self.links[f])  # fmt: skip


# ------------------------------------------------------------------ the task model
class PenTask:
    """The pen-spin task of the hand2-pen-spin scene (supermimic_mlx.dex.scene.build_model), from its compiled MjModel."""

    num_contacts = 15  # finger self-collision labels: link2 / link3 of each finger, then each finger's link4 | tip

    def __init__(
        self, m: mujoco.MjModel, cfg: PenCfg = PenCfg(), decimation: int = PEN_DECIMATION, prefix: str = "robot/"
    ):
        self.cfg = cfg
        self.dt = float(m.opt.timestep) * decimation
        self.max_episode_length = math.ceil(cfg.episode_length_s / self.dt)
        jids = [j for j in range(m.njnt) if m.joint(j).name.startswith(prefix)]
        self.joint_names = [m.joint(j).name for j in jids]
        assert len(jids) == NJ, len(jids)
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jids])
        pen = m.joint(PEN_JOINT).id
        self.pen_qadr, self.pen_dadr = int(m.jnt_qposadr[pen]), int(m.jnt_dofadr[pen])
        lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
        self.joint_range = mx.array(np.maximum(hi - lo, 1e-6).astype(np.float32))  # mjlab's joint_pos_limits (hard)
        key = [k for k in range(m.nkey) if m.key(k).name == "init_state"]
        self.default_q = mx.array(m.key_qpos[key[0]][self.qadr].astype(np.float32) if key else np.zeros(NJ, np.float32))
        assert [m.actuator_trnid[a, 0] for a in range(m.nu)] == jids, "actuators must follow the joint order"
        self.kp = mx.array(m.actuator_gainprm[:, 0].astype(np.float32))
        self.kd = mx.array((-m.actuator_biasprm[:, 2]).astype(np.float32))
        self.nominal_limits = mx.array(m.actuator_forcerange[:, 1].astype(np.float32))  # the torque term's normalizer
        self.kin = HandKinematics(m, f"{prefix}right_palm_link", self.joint_names)
        self.link_idx = mx.array(np.array([self.kin.index(prefix + n) for n in LINK_NAMES], np.int32))
        adr = {m.sensor(s).name: int(m.sensor_adr[s]) for s in range(m.nsensor)}
        slot = lambda f, g: adr[f"finger_collision_right_finger{f}_{g}_col_found"]  # noqa: E731
        self.middle = [slot(f, f"link{k}") for f in range(1, 6) for k in (2, 3)]
        self.distal = [slot(f, "link4") for f in range(1, 6)]
        self.tips = [slot(f, "tip_sensor") for f in range(1, 6)]
        mx.eval(self.joint_range, self.default_q, self.kp, self.kd, self.nominal_limits)

    # -------------------------------------------------------------- contacts
    def contacts_from_sensors(self, sensordata: np.ndarray) -> np.ndarray:
        """(N, 15) collision labels from the finger_collision sensor's found slots: the 10 link2 / link3 slots, then per
        finger its distal link4 OR fingertip (Hand 2's two distal pieces count as one link)."""
        sd = sensordata > 0
        return np.concatenate((sd[:, self.middle], sd[:, self.distal] | sd[:, self.tips]), -1).astype(np.float32)

    # -------------------------------------------------------------- controller
    def controller(self, action, c_prev, q_ref, bias, frozen=None, held=None):
        """Joint targets and the new EMA state: c = alpha clip(0.5 action, +-0.6) + (1 - alpha) c_prev, target = q_ref + c
        - bias (the hand reads q + bias, so the joint settles where the reading is q_ref + c). frozen (bool or 0 / 1,
        (..., 20)): joints held at `held`, the last executed target; the EMA keeps updating underneath."""
        c = self.cfg
        residual = mx.clip(action * c.action_scale, -c.residual_clip, c.residual_clip)
        ema = c.ema_alpha * residual + (1.0 - c.ema_alpha) * c_prev
        target = q_ref + ema - bias
        if frozen is not None:
            target = mx.where(frozen.astype(mx.bool_), held, target)
        return target, ema

    def pd_torque(self, x: mx.array, u: mx.array, kp_ratio: mx.array, kd_ratio: mx.array, limits: mx.array) -> mx.array:
        """Analytic actuator force of the position actuators (MuJoCo's law) with a world's gains and force limits."""
        tau = self.kp * kp_ratio * (u - x[..., :20]) - self.kd * kd_ratio * x[..., 20:40]
        return mx.clip(tau, -limits, limits)

    # -------------------------------------------------------------- geometry
    def links(self, q: mx.array) -> mx.array:
        """The 21 tracked link positions (..., 21, 3) in the palm frame."""
        return mx.take(self.kin.forward(q).P, self.link_idx, axis=-2)

    def axis_points(self, p: mx.array, R: mx.array, bounded: bool = False) -> mx.array:
        return axis_points(p, R, self.cfg.axis_radius, self.cfg.tanh_scale if bounded else None)

    def command(self, ref: dict) -> mx.array:
        """The motion command (89): reference joint angles, bounded reference axis points, reference link positions."""
        n = ref["q"].shape[:-1]
        pts = self.axis_points(ref["p"], ref["R"], True).reshape(n + (6,))
        return mx.concatenate((ref["q"], pts, ref["links"].reshape(n + (63,))), -1)

    # -------------------------------------------------------------- observations
    def actor_obs(
        self, x: mx.array, ref: dict, mem: dict, cam_points: mx.array, key: mx.array | None = None
    ) -> mx.array:
        """Policy observation (155): command (89), q + encoder bias (20), 0.25 qd (20), the camera's bounded axis points
        (6), the last raw action (20). key: the policy group's noise, U(+-0.015) on q and U(+-0.05) on qd before its
        scale; None: noise-free."""
        c = self.cfg
        q, qd = x[..., :20] - self.default_q + mem["bias"], x[..., 20:40]
        if key is not None:
            kq, kv = mx.random.split(key)
            q = q + mx.random.uniform(-c.joint_pos_noise, c.joint_pos_noise, q.shape, key=kq)
            qd = qd + mx.random.uniform(-c.joint_vel_noise, c.joint_vel_noise, qd.shape, key=kv)
        return mx.concatenate((self.command(ref), q, c.joint_vel_scale * qd, cam_points, mem["a1"]), -1)

    def critic_obs(self, x: mx.array, ref: dict, mem: dict) -> mx.array:
        """Critic observation (301), noise-free: command (89), q (20), 0.25 qd (20), the pen's bounded axis points (6),
        the last raw action (20), link positions (63), q - q_ref (20), link position errors (63)."""
        n = x.shape[:-1]
        q, qd, p, R = x[..., :20], x[..., 20:40], x[..., 40:43], x[..., 43:52].reshape(n + (3, 3))
        L = self.links(q)
        pts = self.axis_points(p, R, True).reshape(n + (6,))
        return mx.concatenate((self.command(ref), q - self.default_q, self.cfg.joint_vel_scale * qd, pts, mem["a1"],
                               L.reshape(n + (63,)), q - ref["q"], (L - ref["links"]).reshape(n + (63,))), -1)  # fmt: skip

    @staticmethod
    def flatten_history(hist: mx.array) -> mx.array:
        """The policy input is the single current frame."""
        return hist

    # -------------------------------------------------------------- reward and termination
    def charge(self, mem: dict, tau: mx.array, limits: mx.array) -> mx.array:
        """The overcurrent integrator after a step: x <- clip(x + dt (rho / charge_s - x / leak_s), 0, 1), with the load
        rho = min(|tau| / this world's force limit, 1)."""
        c = self.cfg
        load = mx.minimum(mx.abs(tau) / limits, 1.0)
        return mx.clip(mem["charge"] + self.dt * (load / c.charge_s - mem["charge"] / c.leak_s), 0.0, 1.0)

    def reward(self, x_pose, x1, ref1, mem, action, tau, collision, limits, terms: bool = False):
        """Step reward (already times dt) and, with terms, the per-term values (times dt). x_pose: the state whose
        kinematics the pose terms read (the simulator: the last substep's start, as mjlab's stale xpos; imagination: x1);
        x1: the post-physics state (the joint term); ref1: the reference of this step; mem: the memory before advance;
        tau: actuator forces; collision: the 15 labels (or probabilities); limits: this world's force limits."""
        c = self.cfg
        n = x1.shape[:-1]
        p, R = x_pose[..., 40:43], x_pose[..., 43:52].reshape(n + (3, 3))
        d_pos = sum_last((p - ref1["p"]) ** 2)
        d_pts = _norm(self.axis_points(p, R) - self.axis_points(ref1["p"], ref1["R"])).mean(-1)
        d_link = sum_last((self.links(x_pose[..., :20]) - ref1["links"]) ** 2)
        d_joint = ((x1[..., :20] - ref1["q"]) / self.joint_range / c.sigma_joint_pos) ** 2
        a1, a2 = mem["a1"], mem["a2"]
        charge = self.charge(mem, tau, limits)
        thr = c.overcurrent_threshold
        parts = dict(
            object_pos=c.w_object_pos * mx.exp(-d_pos / c.sigma_object_pos**2),
            object_rot=c.w_object_rot * mx.exp(-((d_pts / c.sigma_object_rot) ** 2)),
            link_pos=c.w_link_pos * mx.exp(-d_link / c.sigma_link_pos**2).mean(-1),
            joint_pos=c.w_joint_pos * mx.exp(-d_joint).mean(-1),
            action_rate=c.w_action_rate * (((action - a1) ** 2).sum(-1) + ((action - 2.0 * a1 + a2) ** 2).sum(-1)),
            torque=c.w_torque * ((tau / self.nominal_limits) ** 2).sum(-1),
            overcurrent=c.w_overcurrent * mx.maximum(charge - thr, 0.0).sum(-1) / (1.0 - thr),
            finger_collision=c.w_finger_collision * collision.sum(-1),
        )
        r = sum(parts.values()) * self.dt
        return r, ({k: v * self.dt for k, v in parts.items()} if terms else None)

    def tracking_errors(self, x: mx.array, ref: dict):
        """The pen's position error (m) and the cosine of its shaft-direction error, in the palm frame."""
        n = x.shape[:-1]
        R = x[..., 43:52].reshape(n + (3, 3))
        return _norm(x[..., 40:43] - ref["p"]), sum_last(R[..., :, 0] * ref["R"][..., :, 0])

    def terminated(self, x_pose: mx.array, ref1: dict) -> mx.array:
        """Drops: position error > 5 cm or shaft angle >= 60 deg (on the pose mjlab's terms read)."""
        c = self.cfg
        e, cos = self.tracking_errors(x_pose, ref1)
        return (e > c.max_pos_error) | (mx.arccos(mx.clip(cos, -1.0, 1.0)) >= math.radians(c.max_shaft_deg))

    def soft_terminated(self, x1: mx.array, ref1: dict) -> mx.array:
        """The differentiable relaxation imagination uses: 1 - (1 - sigmoid((e - 5 cm) / 2 mm)) (1 - sigmoid((cos 60 deg -
        cos) / 0.02))."""
        c = self.cfg
        e, cos = self.tracking_errors(x1, ref1)
        pos = mx.sigmoid((e - c.max_pos_error) / c.soft_pos_temp)
        shaft = mx.sigmoid((math.cos(math.radians(c.max_shaft_deg)) - cos) / c.soft_shaft_temp)
        return 1.0 - (1.0 - pos) * (1.0 - shaft)

    @staticmethod
    def reference_end(mem: dict) -> mx.array:
        """The clip's last frame was tracked: a time-out, not a drop."""
        return mem["time"] + 1 >= mem["length"]

    def unstable(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        """numerical_instability on MuJoCo arrays (N, nq), (N, nv): non-finite state, the pen beyond 3 m of the origin
        or faster than 80 m/s on any axis, a joint faster than 80 rad/s."""
        c = self.cfg
        a, d = self.pen_qadr, self.pen_dadr
        with np.errstate(invalid="ignore"):
            return (~(np.isfinite(qpos).all(-1) & np.isfinite(qvel).all(-1)) | (np.abs(qpos[:, a : a + 3]) > c.unstable_pos).any(-1)
                    | (np.abs(qvel[:, d : d + 3]) > c.unstable_vel).any(-1) | (np.abs(qvel[:, self.dadr]) > c.unstable_vel).any(-1))  # fmt: skip

    # -------------------------------------------------------------- memory
    def advance(self, mem: dict, action, target, c, tau, limits) -> dict:
        """Memory after a step: the EMA state c, the raw-action history, the executed target, the overcurrent charge,
        the clip time (the command's per-step update) and the episode age. The freeze and camera entries are updated by
        their owners (events / emulated freeze, camera.CameraModel / camera.emulate)."""
        out = dict(mem)
        out.update(c1=c, a2=mem["a1"], a1=action, held=target, charge=self.charge(mem, tau, limits), time=mem["time"] + 1,
                   age=mem["age"] + 1)  # fmt: skip
        return out

    def reset_memory(self, n: int) -> dict:
        """A fresh episode's memory: zero controller, action history and charge (mjlab's resets), nominal force limits,
        an unbiased camera; the clip time / start / length, bias, limits and camera entries are the caller's to set."""
        mem = {k: mx.zeros((n,) + s) for k, s in MEM_DIMS.items()}
        mem["length"] = mx.ones((n,))
        mem["limits"] = mx.broadcast_to(self.nominal_limits, (n, NJ))
        mem["cam_bias_R"] = mx.broadcast_to(mx.eye(3), (n, 3, 3))
        return mem
