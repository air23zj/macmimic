# SPDX-License-Identifier: Apache-2.0
# Task definitions ported from wuji-mjlab 5fcc711 (Copyright 2026 Wuji Technology Co., Ltd.; Apache-2.0):
# tasks/reorient/reorient_terms.py, mdp/actions.py, mdp/commands.py, mdp/observations.py, mdp/rewards.py, mdp/cage.py,
# with mjlab 1.6.0's step order (envs/manager_based_rl_env.py). Rewritten in MLX for this repository.
"""The cube-reorientation task as one differentiable MLX model, shared by the simulator and imagination.

The same functions label real transitions (from MuJoCo states, contact sensors and actuator forces) and imagined
ones (from world-model states, predicted contact probabilities and the analytic PD torque), so the simulator's task
and the imagined task cannot drift apart. Per control step, in mjlab's order:

    target = controller(action)            EMA of default + 0.5 * action, held at the default during warm-up
    physics                                (simulator or world model) -> x1
    age += 1
    terminated = cage counter (before this step's update) >= 10;  timed out = age >= episode length
    reward = sum_k w_k r_k(x1, memory, ...) * dt                    (updates the cage counter)
    push (interval disturbance), resets of finished episodes
    command update on the pushed state (goal hold / success window / switch)
    observation of the new state

State x: joint angles q (20), joint velocities qd (20), and the cube's position p (3), rotation R (3x3), linear
velocity v (3) and angular velocity w (3), all in the palm frame (as Dex-Supermimic's state). The palm is fixed within
an episode (a mocap body moved only at resets, its pitch randomized), so in the palm frame the hand's geometry
(kinematics.HandKinematics) and the cube relate directly; the palm's world pose (aux) is needed only for the world
quantities of the critic (fingertip positions, palm orientation) and for gravity-free conversions of pushes. The
goal is stored in the palm frame too; orientation errors are frame-independent.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import mlx.core as mx
import mujoco
import numpy as np

from ..rotations import mm3, mv3, rot_angle_sq, T
from .kinematics import HandFK, HandKinematics

NJ = 20
STATE_DIM = NJ + NJ + 3 + 9 + 3 + 3  # 58
DELTA_DIM = NJ + NJ + 3 + 3 + 3 + 3  # 52


@dataclass(frozen=True)
class ReorientCfg:
    # action (JointPositionOffsetEMAAction)
    action_scale: float = 0.5
    ema_alpha: float = 0.5
    warmup_time_s: float = 0.4
    soft_limit_factor: float = 0.9
    # command (InHandReorientCommand)
    success_threshold: float = 0.2
    success_hold_steps: int = 5
    goal_switch_delay: int = 20
    # cage (CageEscapePenalty / cage_drop)
    cage_margin: float = 0.01
    cage_up_margin: float = 0.03
    cage_up_axis: int = 1  # the palm normal: Hand 2's Y (1); Hand 1's X (0) (supermimic_mlx.dex.scene.SETUPS)
    max_outside_steps: int = 10
    drop_scale: float = 4.0
    counter_decay: float = 0.5
    max_count: float = 15.0
    # reward weights (build_reorient_rewards; action_hf has weight 0)
    w_orientation: float = 15.0
    orientation_bound: float = 0.2
    orientation_margin: float = math.pi
    w_hand_pose: float = -0.2
    w_action_rate: float = -1.0
    w_action_hf: float = 0.0  # jerk of the joint targets, c - 2 c1 + c2, from the episode's third step
    w_torque: float = -24.0
    w_tip_slide: float = -0.3
    w_cage: float = -500.0
    w_finger_collision: float = -1.0
    w_hold: float = 11.4
    w_palm_detach: float = 0.5
    # policy observation noise (build_reorient_observations)
    noise_joint: float = 0.06
    noise_cube_pos: float = 0.008
    noise_cube_ori: float = 0.05
    injection_prob: float = 0.02
    history: int = 3
    episode_length_s: float = 50.0
    fingertip_offset: tuple[float, float, float] = (0.0, 0.0, 0.5)
    fingertip_scale: float = 5.0


# Wuji's registered 50 Hz variant (WujiHand2_Reorient_50Hz: 2 substeps of 10 ms), which every released Dex-Supermimic
# checkpoint trained on: step-counted terms rescaled and the action penalty moved from the raw-action rate to the
# targets' jerk (data/dex/hand2-reorient_task_cfg.txt, from tools/build_dex_scene_mjlab.py).
REORIENT_50HZ = ReorientCfg(ema_alpha=0.3, success_hold_steps=13, goal_switch_delay=50, max_outside_steps=25, max_count=37.5,
                            w_action_rate=0.0, w_action_hf=-30.0, w_hold=4.694)  # fmt: skip
# the released checkpoints' critic frame keeps three of dr_params_privileged's six ratios: object mass, joint damping,
# object size (Dex-Supermimic's first commit; friction and gains are in its per-geom simulator context instead)
RELEASE_DR_INDEX = (1, 4, 5)


# ------------------------------------------------------------------ state packing
def unpack(x: mx.array):
    """x (..., 58) -> q, qd, p, R (..., 3, 3), v, w."""
    return (x[..., :20], x[..., 20:40], x[..., 40:43], x[..., 43:52].reshape(x.shape[:-1] + (3, 3)), x[..., 52:55],
            x[..., 55:58])  # fmt: skip


def pack(q, qd, p, R, v, w) -> mx.array:
    return mx.concatenate((q, qd, p, R.reshape(R.shape[:-2] + (9,)), v, w), -1)


def so3_exp(r: mx.array) -> mx.array:
    """Rotation matrices of rotation vectors (..., 3) (Rodrigues, stable at 0)."""
    th2 = (r * r).sum(-1, keepdims=True)[..., None]
    z = mx.zeros(r.shape[:-1])
    K = mx.stack((z, -r[..., 2], r[..., 1], r[..., 2], z, -r[..., 0], -r[..., 1], r[..., 0], z), -1).reshape(r.shape[:-1] + (3, 3))
    small = th2 < 1e-8
    # the branch not taken is evaluated at a safe angle, or its infinite derivative times where's 0 is NaN
    th2s = mx.where(small, 1.0, th2)
    th = mx.sqrt(th2s)
    a = mx.where(small, 1 - th2 / 6, mx.sin(th) / th)
    b = mx.where(small, 0.5 - th2 / 24, (1 - mx.cos(th)) / th2s)
    return mx.eye(3) + a * K + b * mm3(K, K)


def so3_log(R: mx.array) -> mx.array:
    """Rotation vectors of rotation matrices (..., 3, 3)."""
    c = mx.clip((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2, -1 + 1e-7, 1 - 1e-7)
    th = mx.arccos(c)
    v = mx.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    s = mx.sin(th)[..., None]
    return v * mx.where(s < 1e-6, 0.5, th[..., None] / (2 * mx.maximum(s, 1e-6)))


def integrate(x: mx.array, d: mx.array) -> mx.array:
    """x + delta, the rotation on SO(3): R <- R exp(d_rot) (body-frame increment). delta layout: dq 20, dqd 20, dp 3,
    rotation vector 3, dv 3, dw 3."""
    q, qd, p, R, v, w = unpack(x)
    return pack(q + d[..., :20], qd + d[..., 20:40], p + d[..., 40:43], mm3(R, so3_exp(d[..., 43:46])), v + d[..., 46:49],
                w + d[..., 49:52])  # fmt: skip


def difference(x: mx.array, x1: mx.array) -> mx.array:
    """The delta that integrate() maps x to x1."""
    q, qd, p, R, v, w = unpack(x)
    q1, qd1, p1, R1, v1, w1 = unpack(x1)
    return mx.concatenate((q1 - q, qd1 - qd, p1 - p, so3_log(mm3(T(R), R1)), v1 - v, w1 - w), -1)


def rot6d_last(R: mx.array) -> mx.array:
    """Rows 1 and 2 of a rotation matrix, flattened (mjlab's ``reshape(..., 9)[..., 3:]``)."""
    return R.reshape(R.shape[:-2] + (9,))[..., 3:]


def angle(Ra: mx.array, Rb: mx.array) -> mx.array:
    """Rotation angle between two orientations (quat_error_magnitude)."""
    return mx.sqrt(rot_angle_sq(Ra, Rb) + 1e-12)


# ------------------------------------------------------------------ the task model
MEMORY_KEYS = ("goal", "hold", "goal_timer", "count", "in_window", "window_timer", "reward_window_timer", "reward_hold",
               "reward_hold_snapshot", "within", "cage", "c1", "c2", "a1", "a2", "age")  # fmt: skip


class ReorientTask:
    """The reorient task of one hand scene (supermimic_mlx.dex.scene), built from its compiled MjModel."""

    def __init__(self, m: mujoco.MjModel, cfg: ReorientCfg = REORIENT_50HZ, decimation: int = 2, prefix: str = "robot/"):
        self.cfg = cfg
        self.dr_index: tuple | None = None  # DR ratios of the critic frame: all six, or RELEASE_DR_INDEX (release layout)
        self.dt = float(m.opt.timestep) * decimation
        self.substeps = decimation
        self.max_episode_length = math.ceil(cfg.episode_length_s / self.dt)
        self.warmup_steps = max(0, math.ceil(cfg.warmup_time_s / self.dt - 1e-9))
        jids = [j for j in range(m.njnt) if m.joint(j).name.startswith(prefix)]
        self.joint_names = [m.joint(j).name for j in jids]
        assert len(jids) == NJ, len(jids)
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jids])
        lo, hi = m.jnt_range[jids, 0].astype(np.float32), m.jnt_range[jids, 1].astype(np.float32)
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * cfg.soft_limit_factor
        self.soft_lo_np, self.soft_hi_np = mid - half, mid + half
        self.center, self.half = mx.array((self.soft_lo_np + self.soft_hi_np) / 2), mx.array((self.soft_hi_np - self.soft_lo_np) / 2)
        self.soft_lo, self.soft_hi = mx.array(self.soft_lo_np), mx.array(self.soft_hi_np)
        key = m.key("init_state").id
        self.default_q_np = m.key_qpos[key][self.qadr].astype(np.float32)
        self.default_q = mx.array(self.default_q_np)
        # actuators (position: force = kp ctrl - kp q - kv qd, clamped to forcerange)
        acts = [a for a in range(m.nu)]
        tgt = [m.actuator_trnid[a, 0] for a in acts]
        assert tgt == jids, "actuators must follow the joint order"
        self.kp_np = m.actuator_gainprm[acts, 0].astype(np.float32)
        self.kd_np = (-m.actuator_biasprm[acts, 2]).astype(np.float32)
        self.force_limit_np = m.actuator_forcerange[acts, 1].astype(np.float32)
        self.kp, self.kd, self.force_limit = mx.array(self.kp_np), mx.array(self.kd_np), mx.array(self.force_limit_np)
        # kinematics in the palm frame
        self.palm_body = f"{prefix}right_palm_link"
        self.kin = HandKinematics(m, self.palm_body, self.joint_names)
        names = [n.removeprefix(prefix) for n in self.kin.names]
        self.cage_idx = [i for i, n in enumerate(names) if re.fullmatch(r".*_palm_link|.*_finger.*_link[1-4]", n)]
        assert self.cage_idx[0] == 0, "the palm comes first"
        self.tip_body_idx = [i for i, n in enumerate(names) if re.fullmatch(r".*_finger[1-5]_link4", n)]
        self.tip_sites = [f"{prefix}right_finger{i}_tip" for i in range(1, 6)]
        self.tag_site = f"{prefix}right_wrist_tag"
        q0 = mx.array(self.default_q_np[None])
        tp, tR = self.kin.site(self.kin.forward(q0), self.tag_site)  # the tag is on the mount: fixed in the palm frame
        self.tag_p_palm, self.tag_R_palm = tp[0], tR[0]
        self.contact_layout(m)
        cube = [g for g in range(m.ngeom) if m.geom(g).name == "object/cube"]  # its collision box (at the body origin)
        self.cube_half = mx.array(m.geom_size[cube[0]].astype(np.float32)) if cube else None
        mx.eval(self.center, self.half, self.default_q, self.kp, self.kd, self.tag_p_palm, self.tag_R_palm)

    # -------------------------------------------------------------- contacts
    def contact_layout(self, m: mujoco.MjModel) -> None:
        """Indices into sensordata of the "found" sensors, in Dex-Supermimic's contact layout: 5 fingertips (each:
        its link4 or (Hand 2) tip-sensor geom touches the cube), palm / proximal, distal, one finger self-collision
        slot per finger geom (finger_collision): 32 values on Hand 2 (25 slots), 23 on Hand 1 (16)."""
        def found(prefix):
            out = []
            for s in range(m.nsensor):
                n = m.sensor(s).name
                if n.startswith(prefix) and n.endswith("_found"):
                    out.append((n, int(m.sensor_adr[s])))
            return out

        tips = found("tip_object_contact_")
        self.tip_groups = [[adr for n, adr in tips if re.search(rf"_finger{i}_(link4|tip_sensor)_col_found$", n)] for i in range(1, 6)]
        self.palm_found = [adr for _, adr in found("palm_object_found_")]
        self.distal_found = [adr for _, adr in found("distal_finger_object_found_")]
        self.collision_found = [adr for _, adr in found("finger_collision_")]
        assert all(len(g) == len(self.tip_groups[0]) > 0 for g in self.tip_groups) and self.collision_found, self.tip_groups
        self.num_contacts = 5 + 1 + 1 + len(self.collision_found)

    def contacts_from_sensors(self, sensordata: np.ndarray) -> np.ndarray:
        """(N, num_contacts) contact labels from the simulator's sensordata."""
        sd = sensordata > 0
        tips = np.stack([sd[:, g].any(-1) for g in self.tip_groups], -1)
        palm = sd[:, self.palm_found].any(-1, keepdims=True)
        distal = sd[:, self.distal_found].any(-1, keepdims=True)
        return np.concatenate((tips, palm, distal, sd[:, self.collision_found]), -1).astype(np.float32)

    # -------------------------------------------------------------- controller
    def controller(self, action: mx.array, c1: mx.array, age: mx.array) -> mx.array:
        """Joint targets: EMA of the clamped offset target, held at the default during warm-up."""
        raw = mx.clip(self.default_q + mx.clip(action, -1.0, 1.0) * self.cfg.action_scale, self.soft_lo, self.soft_hi)
        smoothed = self.cfg.ema_alpha * raw + (1.0 - self.cfg.ema_alpha) * c1
        return mx.where((age < self.warmup_steps)[..., None], self.default_q, smoothed)

    def pd_torque(self, x: mx.array, u: mx.array, kp_ratio: mx.array, kd_ratio: mx.array) -> mx.array:
        """Analytic actuator force of the position actuators (MuJoCo's law), for imagined steps."""
        q, qd = x[..., :20], x[..., 20:40]
        tau = self.kp * kp_ratio * (u - q) - self.kd * kd_ratio * qd
        return mx.clip(tau, -self.force_limit, self.force_limit)

    # -------------------------------------------------------------- geometry
    def fk(self, x: mx.array) -> HandFK:
        """The hand's kinematics (positions, rotations, velocities) of state x: computed once per state and shared
        by the reward, the cage and the critic context."""
        return self.kin.forward(x[..., :20], x[..., 20:40])

    def tip_velocities(self, fk: HandFK) -> mx.array:
        """Palm-frame linear velocities (..., 5, 3) of the fingertip sites (the palm does not move in an episode)."""
        return mx.stack([self.kin.site_velocity(fk, s) for s in self.tip_sites], -2)

    def cage_bounds(self, P: mx.array):
        c = self.cfg
        hand = P[..., self.cage_idx, :]
        lo = hand.min(-2) - c.cage_margin
        hi = hand.max(-2) + c.cage_margin
        up = mx.arange(3) == c.cage_up_axis
        return lo, mx.where(up, hand[..., c.cage_up_axis].max(-1, keepdims=True) + c.cage_up_margin, hi)

    def cage_outside(self, P: mx.array, cube_in_palm: mx.array, soft: bool = False) -> mx.array:
        """1 where the cube center is outside the hand's box. soft (imagination, as Dex-Supermimic):
        sigmoid(signed distance / 2 mm), the signed distance being the largest per-axis excess."""
        lo, hi = self.cage_bounds(P)
        if soft:
            return mx.sigmoid(mx.maximum(lo - cube_in_palm, cube_in_palm - hi).max(-1) / 0.002)
        return (self.cage_escape(P, cube_in_palm) > 0).astype(mx.float32)

    def cage_counter(self, x1: mx.array, mem: dict, P: mx.array, soft: bool = False) -> mx.array:
        """The cage counter after a step (reward()'s second output) from the hand's body positions P alone: what the
        termination head's features need (no velocities, no other reward term)."""
        return self._counter(self.cage_outside(P, x1[..., 40:43], soft), mem)

    def _counter(self, outside: mx.array, mem: dict) -> mx.array:
        c = self.cfg
        return mx.minimum(outside * (mem["cage"] + 1) + (1 - outside) * mx.maximum(mem["cage"] - c.counter_decay, 0.0), c.max_count)

    def cage_escape(self, P: mx.array, cube_in_palm: mx.array) -> mx.array:
        """Distance (L1 over axes) of the cube center outside the hand's bounding box in the palm frame."""
        c = self.cfg
        hand = P[..., self.cage_idx, :]
        lo = hand.min(-2) - c.cage_margin
        hi = hand.max(-2) + c.cage_margin
        up = mx.arange(3) == c.cage_up_axis
        hi = mx.where(up, hand[..., c.cage_up_axis].max(-1, keepdims=True) + c.cage_up_margin, hi)
        return (mx.maximum(lo - cube_in_palm, 0) + mx.maximum(cube_in_palm - hi, 0)).sum(-1)

    # -------------------------------------------------------------- command
    def command_update(self, cube_R: mx.array, mem: dict, next_goal: mx.array, soft: bool = False) -> dict:
        """InHandReorientCommand._update_command; next_goal (..., 3, 3) is used where the goal switches. soft: the
        differentiable relaxation imagination uses (as Dex-Supermimic): sigmoids for 'within', success and switch,
        timers as products, so the hold bonus and the goal logic pass gradients to the cube's orientation."""
        if soft:
            return self._command_update_soft(cube_R, mem, next_goal)
        c = self.cfg
        goal_timer = mem["goal_timer"] + 1
        within = angle(cube_R, mem["goal"]) < c.success_threshold
        approaching = mem["in_window"] < 0.5
        hold = mx.where(approaching & within, mem["hold"] + 1, mx.where(approaching, 0.0, mem["hold"]))
        just = approaching & (hold >= c.success_hold_steps)
        in_window = (mem["in_window"] > 0.5) | just
        window_timer = mx.where(just, 0.0, mem["window_timer"])
        hold = mx.where(just, 0.0, hold)
        count = mem["count"] + just
        window_timer = mx.where(in_window, window_timer + 1, window_timer)
        reward_hold = mx.where(in_window & within, mem["reward_hold"] + 1, mem["reward_hold"])
        reward_hold = mx.where(just, 0.0, reward_hold)
        switch = in_window & (window_timer >= c.goal_switch_delay)  # min_goal_interval 0
        out = dict(mem)
        out["goal"] = mx.where(switch[..., None, None], next_goal, mem["goal"])
        out["reward_window_timer"] = window_timer
        out["reward_hold_snapshot"] = reward_hold
        out["in_window"] = mx.where(switch, 0.0, in_window.astype(mx.float32))
        out["window_timer"] = mx.where(switch, 0.0, window_timer)
        out["hold"] = mx.where(switch, 0.0, hold)
        out["goal_timer"] = mx.where(switch, 0.0, goal_timer)
        out["reward_hold"] = mx.where(switch, 0.0, reward_hold)
        out["within"] = within.astype(mx.float32)
        out["count"] = count
        out["success"] = just.astype(mx.float32)
        out["switched"] = switch.astype(mx.float32)
        return out

    def _command_update_soft(self, cube_R: mx.array, mem: dict, next_goal: mx.array) -> dict:
        c = self.cfg
        err = angle(cube_R, mem["goal"])
        within = mx.sigmoid((c.success_threshold - err) / 0.02)
        window = mem["in_window"]
        approaching = 1 - window
        hold = approaching * within * (mem["hold"] + 1) + window * mem["hold"]
        succeeded = approaching * mx.sigmoid((hold - c.success_hold_steps + 0.5) / 0.25)
        window = window + (1 - window) * succeeded
        timer = (1 - succeeded) * mem["window_timer"] + window
        count = (1 - succeeded) * (mem["reward_hold"] + window * within)
        switch = window * mx.sigmoid((timer - c.goal_switch_delay + 0.5) / 0.25)
        out = dict(mem)
        out["goal"] = mx.where((switch > 0.5)[..., None, None], next_goal, mem["goal"])  # a hard switch keeps goals on SO(3)
        out["hold"] = (1 - switch) * (1 - succeeded) * hold
        out["goal_timer"] = (1 - switch) * (mem["goal_timer"] + 1)
        out["in_window"] = (1 - switch) * window
        out["window_timer"] = (1 - switch) * timer
        out["reward_window_timer"] = timer
        out["reward_hold"] = (1 - switch) * count
        out["reward_hold_snapshot"] = count
        out["within"] = within
        out["count"] = mem["count"] + succeeded
        out["success"], out["switched"] = succeeded, switch
        return out

    def reset_memory(self, n: int, goal: mx.array) -> dict:
        z = mx.zeros((n,))
        mem = {k: z for k in MEMORY_KEYS if k not in ("goal", "c1", "c2", "a1", "a2")}
        c0 = mx.broadcast_to(self.default_q, (n, NJ))
        mem.update(goal=goal, c1=c0, c2=c0, a1=mx.zeros((n, NJ)), a2=mx.zeros((n, NJ)))
        mem["success"], mem["switched"] = z, z
        return mem

    # -------------------------------------------------------------- observations
    def norm_q(self, q: mx.array) -> mx.array:
        return mx.clip((q - self.center) / (self.half + 1e-6), -1.0, 1.0)

    def cube_in_tag(self, p, R, goal, tag_p, tag_R):
        pos = mv3(T(tag_R), p - tag_p)
        err = mm3(mm3(T(tag_R), R), T(mm3(T(tag_R), goal)))  # cube_tag * goal_tag^-1
        return pos, rot6d_last(err)

    def observation(self, x: mx.array, mem: dict, aux: dict) -> mx.array:
        """Noise-free policy observation (69): normalized joints, joint-to-target error, cube position in the tag
        frame, cube-to-goal rotation error in the tag frame, previous raw action."""
        q, qd, p, R, v, w = unpack(x)
        pos, ori = self.cube_in_tag(p, R, mem["goal"], self.tag_p_palm, self.tag_R_palm)
        return mx.concatenate((self.norm_q(q), self.norm_q(q) - self.norm_q(mem["c1"]), pos, ori, mem["a2"]), -1)

    def noisy_observation(self, obs: mx.array, key: mx.array, outliers: bool = True) -> mx.array:
        """Policy-group corruption: joints U(+-0.06); cube position: 2 % uniform outliers in [-0.5, 0.5]^3, then
        U(+-0.008); cube orientation error: 2 % random-rotation outliers, then N(0, 0.05^2). outliers=False: the
        small noise only (the same random draws)."""
        c = self.cfg
        p_out = c.injection_prob if outliers else 0.0
        k = mx.random.split(key, 7)
        n = obs.shape[:-1]
        qn = obs[..., :20] + mx.random.uniform(-c.noise_joint, c.noise_joint, n + (20,), key=k[0])
        pos = mx.where(mx.random.uniform(shape=n + (1,), key=k[1]) < p_out,
                       mx.random.uniform(-0.5, 0.5, n + (3,), key=k[2]), obs[..., 40:43])  # fmt: skip
        pos = pos + mx.random.uniform(-c.noise_cube_pos, c.noise_cube_pos, n + (3,), key=k[3])
        rq = mx.random.normal(n + (4,), key=k[4])
        rand_R = quat_wxyz_to_mat(rq / mx.linalg.norm(rq, axis=-1, keepdims=True))
        ori = mx.where(mx.random.uniform(shape=n + (1,), key=k[5]) < p_out, rot6d_last(rand_R), obs[..., 43:49])
        ori = ori + c.noise_cube_ori * mx.random.normal(ori.shape, key=k[6])
        return mx.concatenate((qn, obs[..., 20:40], pos, ori, obs[..., 49:]), -1)

    @staticmethod
    def flatten_history(hist: mx.array) -> mx.array:
        """(..., H, 69) frames (oldest first) -> the actor input: each term's history, term after term."""
        sizes = (20, 20, 3, 6, 20)
        out, s = [], 0
        for k in sizes:
            out.append(hist[..., s : s + k].reshape(hist.shape[:-2] + (-1,)))
            s += k
        return mx.concatenate(out, -1)

    def task_frame(self, x: mx.array, mem: dict, aux: dict, fk: HandFK | None = None) -> mx.array:
        """The critic's clean current-frame task context (frame_dim: 165, or 162 in the release layout): Wuji's critic
        terms without history."""
        c = self.cfg
        q, qd, p, R, v, w = unpack(x)
        P = (fk or self.kin.forward(q)).P
        pos, ori = self.cube_in_tag(p, R, mem["goal"], self.tag_p_palm, self.tag_R_palm)
        nq = self.norm_q(q)
        tips = aux["palm_p"][..., None, :] + mv3(mx.expand_dims(aux["palm_R"], -3), P[..., self.tip_body_idx, :])
        tips = ((tips - aux["env_origin"][..., None, :] - mx.array(c.fingertip_offset)) * c.fingertip_scale).reshape(q.shape[:-1] + (15,))
        progress = mx.stack((mem["hold"] / c.success_hold_steps, mem["reward_window_timer"] / c.goal_switch_delay,
                             mem["age"] / self.max_episode_length, mem["count"]), -1)  # fmt: skip
        cage = mx.minimum(mem["cage"] / c.max_outside_steps, 1.0)[..., None]
        base = (nq, nq - self.norm_q(mem["c1"]), pos, ori, mem["a2"], q - self.default_q, qd, tips)
        dr = aux["dr"] if self.dr_index is None else mx.take(aux["dr"], mx.array(self.dr_index), axis=-1)
        priv = (pos, ori, v, w, aux["pert_dir"], aux["pert_vel"], progress, cage, dr, rot6d_last(aux["palm_R"]))  # v, w palm frame
        return mx.concatenate(base + priv, -1)

    @property
    def frame_dim(self) -> int:
        """Size of task_frame(): 165, or 162 with the release layout's three DR ratios."""
        return 159 + (6 if self.dr_index is None else len(self.dr_index))

    # -------------------------------------------------------------- reward and termination
    def terminated(self, mem: dict) -> mx.array:
        """cage_drop with the counter of the previous step (mjlab checks terminations before the reward)."""
        return mem["cage"] >= self.cfg.max_outside_steps

    def soft_terminated(self, mem: dict, temp: float = 0.25) -> mx.array:
        return mx.sigmoid((mem["cage"] - (self.cfg.max_outside_steps - 0.5)) / temp)

    def reward(self, x1: mx.array, mem: dict, aux: dict, action: mx.array, contact: mx.array, tau: mx.array,
               terms: bool = False, fk: HandFK | None = None, target: mx.array | None = None, soft: bool = False):  # fmt: skip
        """Step reward (already times dt) at the post-physics state x1, with the command state of the previous
        update, the raw action of this step (mem a1 / a2: the two before), contact labels or probabilities (..., 32)
        and the actuator forces. Returns (reward, cage counter after this step[, per-term values])."""
        c = self.cfg
        q, qd, p, R, v, w = unpack(x1)
        fk = fk or self.fk(x1)
        outside = self.cage_outside(fk.P, p, soft)  # the cube's position is already in the palm frame
        counter = self._counter(outside, mem)
        err = angle(R, mem["goal"])
        r_ori = mx.where(err <= c.orientation_bound, 1.0, mx.maximum(1.0 - (err - c.orientation_bound) / c.orientation_margin, 0.0))
        r_pose = ((q - self.default_q) ** 2).sum(-1)
        a1, a2 = mem["a1"], mem["a2"]
        r_rate = ((action - a1) ** 2).sum(-1) + ((action - 2.0 * a1 + a2) ** 2).sum(-1)
        r_hf = mx.zeros(r_rate.shape) if target is None else mx.where(mem["age"] >= 2, ((target - 2.0 * mem["c1"] + mem["c2"]) ** 2).sum(-1), 0.0)
        # unnormalized: Wuji's torque_penalty divides by robot.data.actuator_effort_limit only if it exists, and mjlab's
        # entity data has no such field (upstream's term = -24 * sum(actuator_force^2), checked to 4e-6)
        r_torque = (tau**2).sum(-1)
        tip_v = self.tip_velocities(fk)
        r_slide = (mx.linalg.norm(tip_v - v[..., None, :], axis=-1) * contact[..., :5]).sum(-1)
        r_cage = outside * counter / c.max_outside_steps * c.drop_scale
        r_coll = contact[..., 7:].sum(-1)
        r_hold = mem["in_window"] * mem["within"] * mem["reward_hold_snapshot"]
        r_detach = (1.0 - contact[..., 5]) * contact[..., 6]
        parts = dict(orientation=c.w_orientation * r_ori, hand_pose=c.w_hand_pose * r_pose, action_rate=c.w_action_rate * r_rate,
                     action_hf=c.w_action_hf * r_hf,
                     torque=c.w_torque * r_torque, tip_slide=c.w_tip_slide * r_slide, cage=c.w_cage * r_cage,
                     finger_collision=c.w_finger_collision * r_coll, hold=c.w_hold * r_hold, palm_detach=c.w_palm_detach * r_detach)  # fmt: skip
        r = sum(parts.values()) * self.dt
        if terms:
            return r, counter, {k: v * self.dt for k, v in parts.items()} | {"angle": err, "outside": outside}
        return r, counter

    def advance_controller(self, mem: dict, action: mx.array, target: mx.array) -> dict:
        """Controller memory after a step: the new target and the raw action history."""
        out = dict(mem)
        out["c2"], out["c1"], out["a2"], out["a1"], out["age"] = mem["c1"], target, mem["a1"], action, mem["age"] + 1
        return out


def quat_wxyz_to_mat(q: mx.array) -> mx.array:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return mx.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(q.shape[:-1] + (3, 3))  # fmt: skip


def random_rotations(n: int, key: mx.array) -> mx.array:
    """Uniform rotations on SO(3) (random_quat_uniform)."""
    q = mx.random.normal((n, 4), key=key)
    return quat_wxyz_to_mat(q / mx.linalg.norm(q, axis=-1, keepdims=True))
