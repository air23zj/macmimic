# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
# Modifications Copyright 2026 the supermimic-mlx authors: ported from wuji-mjlab 5fcc711
# (src/wuji_mjlab/tasks/pen_spin/config/wuji_hand2/env_cfgs.py: the domain randomization, fingertip bumps, curriculum,
# reset noise and action mask settings; pen_spin_env_cfg.py: configure_pen_dimensions_dr,
# pin_pen_dimensions_to_hardware; mdp/events.py; mdp/commands.py: adaptive sampling, first-frame hold, bin outcomes;
# mdp/actions.py: the action mask; mdp/curriculums.py; envs/mdp/events.py: randomize_contact_params) and of the
# mjlab 1.6.0 dr helpers they call
# (envs/mdp/dr: body_com_offset, geom_friction, pd_gains, encoder_bias, pseudo_inertia, dof_armature, joint_friction,
# effort_limits, geom._recompute_geom_bounds; Copyright 2025, The mjlab Developers), from torch to NumPy on
# mujoco.batch. Both Apache-2.0.
"""Simulator-side events of the Hand 2 pen-spin task on mujoco.batch: startup domain randomization, the 46-value
simulator context, the adaptive start sampler, resets onto the reference, the pen's wrench pulses, fingertip bumps and
the action freeze, all scaled by one step-based curriculum.

Interface (one instance per batch; NumPy, CPU). Per control step, in mjlab's order::

    ev = PenEvents(model, batch, num_envs, rng, store)    # store: supermimic_mlx.dex.pen.clips.ClipStore
    ev.startup()                                           # once: per-world model fields, then Batch.set_const()
    ev.reset(ids, ev.sample_starts(ids), step)             # all worlds once (env.reset)
    loop:
        f = ev.freeze(step, age)              # action processing; age: steps since the reset, 0 on the first step
        target, c = task.controller(..., frozen=f.applied, held=mem["held"]); memory frozen / freeze_left <- f
        batch.step(nstep=4); age += 1; step += 1
        terminations, rewards
        wrench = ev.disturb(step, age)        # step events: write xfrc_applied (N, 29, 6), before the resets
        ev.report_failures(ended, t, failed)  # every step, before the resets (empty arrays when nothing ended)
        ev.reset(ended, ev.sample_starts(ended), step)

- The curriculum ``level(step) = clamp((step - 40000) / 200000, 0, 1)`` (linear_step_curriculum) scales the pen
  pulses, the bumps, the freeze and the reset noise. Upstream's events read the level computed at the last reset (the
  common step counter of the last step that reset any world); pass that counter as ``step``.
- ``context()`` (N, 46) is Dex-Supermimic's simulator context: 6 summary ratios (dr_params_privileged over the 26 hand
  contact geoms and the pen's body and 3 geoms: friction, pen mass, mean Kp, mean Kd, joint damping, pen size), then
  the 20 Kp and 20 Kd ratios. Upstream quirks kept: the damping ratio is 0.7 in every world (dof_damping is not
  randomized and the 6 undamped joints count 0, as default 0 / max(0, 1e-8)); the size ratio is 8/9 at the nominal pen
  (the cylinder's unused third size entry counts 0).
- ``randomize=False`` is upstream's play mode: no startup randomization (play pins the pen to the hardware pen, 14.9 mm
  x 250 mm, which is the compiled one), no pulses, bumps or freezes, no reset noise, and play's sampler (a uniform clip
  from its first frame after a 1 s hold).
- The action freeze is :func:`freeze_step` (a world without a freeze starts one with probability 0.06 x level, on 3
  random joints, for U{1 .. max(round(1 + 4 level), 1)} steps; it counts down at the start of each step and cannot
  restart on the step it ends; it is applied only from the world's second step after a reset); imagination emulates
  the same rule on the memory entries ``frozen`` / ``freeze_left`` and ``age`` (see freeze_step).

Upstream behaviours kept on purpose: the pen's COM offset (object_com_axial / _radial) is overwritten by object_mass,
whose pseudo-inertia starts from the default COM (mjlab dr/body.py:536-541), so every world keeps the default COM; the
pen pulse reads the pen orientation one physics substep stale (bind the batch before stepping; ``batch.step`` with
stage NONE leaves xquat at the last substep's start, as mjlab's derived fields).

Not reproduced exactly: the random streams (NumPy instead of torch; same distributions, different samples); mjlab's
Jacobi eigen-solver (NumPy's eigh gives the same inertia tensor, possibly another principal-frame representation);
the bump offset is drawn isotropically in the world frame (upstream rotates an isotropic draw by the link's inertial
frame: the same distribution); the bump radius uses this MuJoCo's mesh bounding spheres (<= 0.03 mm from mjlab's
compile); ``stat.meaninertia`` (the solver's tolerance scale) stays at its compiled value in every world, as in the
reorient port (mujoco.batch keeps no per-world statistics; MuJoCo Warp shares world 0's recomputed value).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import mujoco
import numpy as np

from ... import nprot
from .. import assets as A
from ..events import _entity_ids, geom_bounds, quat_mul
from ..scene import PEN_DECIMATION
from .clips import CLIP_DT, ClipStore
from .task import LINK_NAMES, NJ, PEN_JOINT, PenCfg

ROBOT, OBJECT = "robot/", "object/"
CONTACT_GEOMS = ("right_palm_collision", r"right_finger[1-5]_(link[1-4]|tip_sensor)_col")  # PEN_SPIN_HAND_CONTACT_GEOMS
PEN_GEOMS = ("cube", "A_bottom", "A_top")  # the shaft, then the two marker boxes (preserve_order)
BUMP_BODIES = (r"right_finger._link4",)
_BOX = (0.018, 0.018, 0.036)  # marker box edges: across, across, along the shaft (m)
_ENDS = 2 * _BOX[2]  # length taken by the two boxes; their centres sit _BOX[2] / 2 inside the ends


@dataclass(frozen=True)
class PenEventsCfg:
    """Event, sampler and curriculum parameters of WujiHand2 pen spin (training config), term by term."""

    physics_dt: float = 0.005
    decimation: int = PEN_DECIMATION
    # startup, in upstream's order (_configure_hand2_domain_randomization, then pen_dimensions)
    com_axial_range: tuple[float, float] = (-0.04, 0.04)  # object_com_axial: add, body x (overwritten by object_mass)
    com_radial_range: tuple[float, float] = (-0.0005, 0.0005)  # object_com_radial: add, body y, z
    friction_range: tuple[float, float] = (0.35, 1.4)  # robot_friction: abs, log-uniform, sliding, per geom
    torsional_range: tuple[float, float] = (0.5, 2.0)  # robot_torsional_friction: scale, log-uniform, per geom
    timeconst_range: tuple[float, float] = (1.0, 2.0)  # contact_params: one scale per world for all contact geoms
    dampratio_range: tuple[float, float] = (0.8, 1.2)
    width_range: tuple[float, float] = (1.0, 2.0)
    dmin_range: tuple[float, float] = (0.5, 1.0)
    pen_alpha_range: tuple[float, float] = (0.5 * math.log(0.4), 0.5 * math.log(1.6))  # object_mass: mass x e^(2 alpha)
    kp_range: tuple[float, float] = (0.9, 1.1)  # pd_gains: scale, log-uniform, per actuator
    kd_range: tuple[float, float] = (0.8, 1.1)
    encoder_bias_range: tuple[float, float] = (-0.01, 0.01)  # encoder_bias: per joint
    link_alpha_range: tuple[float, float] = (-0.458, 0.203)  # robot_link_inertial: mass x 0.4-1.5 ...
    link_stretch_range: tuple[float, float] = (-0.2, 0.2)  # ... and an axis stretch per principal axis
    armature_range: tuple[float, float] = (0.5, 2.0)  # robot_dof_armature: scale, log-uniform, per dof
    frictionloss_range: tuple[float, float] = (0.5, 1.5)  # robot_joint_friction: scale, uniform, per dof
    effort_range: tuple[float, float] = (0.7, 1.05)  # robot_effort_limits: scale of actuator_forcerange, uniform
    pen_diameter_range: tuple[float, float] = (0.014, 0.016)  # pen_dimensions (configure_pen_dimensions_dr)
    pen_length_range: tuple[float, float] = (0.205, 0.265)
    # reset_to_reference_state: slide along and roll about the shaft, x the curriculum
    slide_range: tuple[float, float] = (-0.02, 0.02)
    roll_range: tuple[float, float] = (-math.radians(20.0), math.radians(20.0))
    # motion command: adaptive start sampling and first-frame hold (play: uniform clip, frame 0, play_hold_s)
    bin_s: float = 0.5
    uniform_mix: float = 0.2
    ema_decay: float = 0.99
    update_steps: int = 40
    hold_prob: float = 0.15
    hold_s: tuple[float, float] = (0.5, 3.0)
    play_hold_s: float = 1.0
    # object_disturbance (apply_object_disturbance_wrench)
    pulse_grav_mult_range: tuple[float, float] = (1.0, 2.0)
    pulse_angular_accel: float = 375.0
    pulse_active_s: tuple[float, float] = (0.2, 0.4)
    pulse_silence_s: tuple[float, float] = (0.5, 1.2)
    pulse_decay_to: float = 0.02
    pulse_warmup_s: float = 1.0
    # fingertip_random_force (apply_link_random_force) on right_finger{1..5}_link4
    bump_grav_mult_range: tuple[float, float] = (0.0, 4.0)
    bump_force_scale: tuple[float, ...] = (2.8, 1.6, 1.6, 1.6, 1.6)
    bump_offset_scale: float = 0.9
    bump_duration_s: tuple[float, float] = (0.1, 0.3)
    bump_cooldown_s: tuple[float, float] = (0.5, 1.5)
    # disturbance_success_rate (linear_step_curriculum)
    curriculum_warmup_steps: int = 40_000
    curriculum_total_steps: int = 240_000

    @property
    def step_dt(self) -> float:
        return self.physics_dt * self.decimation

    @property
    def bin_frames(self) -> int:
        return max(1, round(self.bin_s / CLIP_DT))

    @property
    def hold_steps(self) -> tuple[int, int]:
        return round(self.hold_s[0] / CLIP_DT), round(self.hold_s[1] / CLIP_DT)

    @property
    def play_hold_steps(self) -> int:
        return round(self.play_hold_s / CLIP_DT)


def curriculum_level(step: int, warmup: int = 40_000, total: int = 240_000) -> float:
    """linear_step_curriculum: 0 through ``warmup`` common steps, then linear to 1 at ``total``."""
    return float(min(max((step - warmup) / float(total - warmup), 0.0), 1.0))


# ------------------------------------------------------------------ the action freeze (actions.py _update_action_mask)
class Freeze(NamedTuple):
    frozen: np.ndarray  # (N, 20) bool: the joints of each world's freeze (memory "frozen"); all False without one
    freeze_left: np.ndarray  # (N,) int: its remaining steps, this one included; 0 without one (memory "freeze_left")
    applied: np.ndarray  # (N, 20) bool: the joints the controller holds this step: frozen, once age > 0


def freeze_prob(level: float, cfg: PenCfg = PenCfg()) -> float:
    """Per-step probability that a world without a freeze starts one."""
    return cfg.freeze_prob * level


def freeze_max_steps(level: float, cfg: PenCfg = PenCfg()) -> int:
    """Longest freeze at this level: max(round(1 + 4 level), 1) (Python's round, half to even)."""
    lo, hi = cfg.freeze_min_steps, cfg.freeze_max_steps
    return max(int(round(lo + (hi - lo) * level)), lo)


def freeze_step(frozen, freeze_left, age, level: float, rng: np.random.Generator, cfg: PenCfg = PenCfg()) -> Freeze:
    """One step of the action freeze, at the start of the step (before the controller). The rule, which imagination
    must emulate on the memory entries ``frozen``, ``freeze_left`` and ``age``:

    1. a world with a freeze (freeze_left > 0) counts it down by 1; at 0 it ends and its joints are released;
    2. a world that had no freeze at the start of this step starts one with probability freeze_prob(level): 3 joints
       drawn uniformly without replacement, freeze_left ~ U{1 .. freeze_max_steps(level)} (a world whose freeze ended
       in rule 1 does not restart this step);
    3. the controller holds ``applied = frozen & (age > 0)``: a world on its first step after a reset (age 0, no
       executed target yet) applies nothing, but a freeze it started keeps counting from there.

    frozen (N, 20) bool, freeze_left (N,) int: the state after the previous step (zeros after a reset); age (N,):
    control steps since the reset, before this step. Returns the new state and the applied mask (new arrays)."""
    left = np.asarray(freeze_left, np.int64)
    active = left > 0
    left = left - active
    frozen = np.asarray(frozen, bool) & (left > 0)[:, None]
    fire = np.flatnonzero(~active & (rng.random(len(left)) < freeze_prob(level, cfg)))
    if len(fire):
        chosen = np.argsort(rng.random((len(fire), frozen.shape[1])), -1)[:, : cfg.freeze_joints]
        frozen[fire] = False
        frozen[fire[:, None], chosen] = True
        left[fire] = rng.integers(cfg.freeze_min_steps, freeze_max_steps(level, cfg) + 1, len(fire))
    return Freeze(frozen, left, frozen & (np.asarray(age) > 0)[:, None])


# ------------------------------------------------------------------ inertial helpers
def pseudo_inertia(mass, ipos, inertia, iquat, alpha, stretch=None):
    """mjlab dr.pseudo_inertia with a density scale alpha and an axis stretch d (no shear, no COM shift): J' = U J U^T,
    U = e^alpha diag(e^d1, e^d2, e^d3, 1), J the 4x4 pseudo-inertia of the default (mass, COM ipos, principal moments
    and frame). Returns J''s mass, COM, ascending principal moments and principal frame (wxyz, det +1). The COM comes
    from the default's, scaled by the stretch: a COM offset written before is lost (upstream's object_mass)."""
    eye = np.eye(3)
    R = nprot.quat_to_mat(iquat)
    I_com = np.einsum("...ij,...j,...kj->...ik", R, inertia, R)

    def shift(m, c):  # parallel-axis term m (|c|^2 I - c c^T)
        return m[..., None, None] * ((c * c).sum(-1)[..., None, None] * eye - c[..., :, None] * c[..., None, :])

    I_o = I_com + shift(mass, ipos)
    sigma = 0.5 * np.trace(I_o, axis1=-2, axis2=-1)[..., None, None] * eye - I_o
    D = np.exp(np.zeros(np.shape(ipos)) if stretch is None else stretch)
    s2 = np.exp(2.0 * np.asarray(alpha))
    sigma = s2[..., None, None] * D[..., :, None] * sigma * D[..., None, :]
    m = s2 * mass
    c = D * ipos  # h' / m' = e^(2 alpha) D m c / (e^(2 alpha) m)
    I_c = np.trace(sigma, axis1=-2, axis2=-1)[..., None, None] * eye - sigma - shift(m, c)
    moments, V = np.linalg.eigh(I_c)
    V = np.where((np.linalg.det(V) < 0)[..., None, None] & (np.arange(3) == 2), -V, V)
    return m, c, moments, nprot.mat_to_quat(V)


def pen_inertia(radius, length, mass):
    """(axial, transverse) principal moments of the pen with its mass spread uniformly over the shaft (a cylinder of
    the total length less the two boxes) and the two 18 x 18 x 36 mm marker boxes (randomize_pen_dimensions)."""
    shaft = length - _ENDS
    end = length / 2 - _BOX[2] / 2
    v_shaft, v_box = np.pi * radius**2 * shaft, _BOX[0] * _BOX[1] * _BOX[2]
    density = mass / (v_shaft + 2 * v_box)
    m_shaft, m_box = density * v_shaft, density * v_box
    axial = m_shaft * radius**2 / 2 + 2 * m_box * (_BOX[0] ** 2 + _BOX[1] ** 2) / 12
    transverse = m_shaft * (3 * radius**2 + shaft**2) / 12 + 2 * m_box * ((_BOX[0] ** 2 + _BOX[2] ** 2) / 12 + end**2)
    return axial, transverse


def _unit(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.standard_normal((n, 3))
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


class Starts(NamedTuple):
    clip: np.ndarray  # (n,) clip index into the ClipStore
    t0: np.ndarray  # (n,) start frame within the clip (0 when holding)
    hold: np.ndarray  # (n,) steps the first frame is held before the clip plays (0: none); clip time = t0 - hold


class _PenIndex:
    """Model ids of everything the events touch."""

    def __init__(self, m: mujoco.MjModel):
        obj = mujoco.mjtObj
        self.contact_geoms = _entity_ids(m, obj.mjOBJ_GEOM, m.ngeom, ROBOT, CONTACT_GEOMS)
        self.pen_body = int(_entity_ids(m, obj.mjOBJ_BODY, m.nbody, OBJECT, ("cube",))[0])
        self.pen_geoms = np.array([m.geom(OBJECT + g).id for g in PEN_GEOMS], np.int64)
        pen = m.joint(PEN_JOINT)
        self.pen_qadr, self.pen_dofadr = int(pen.qposadr[0]), int(pen.dofadr[0])
        free = mujoco.mjtJoint.mjJNT_FREE
        joints = [j for j in _entity_ids(m, obj.mjOBJ_JOINT, m.njnt, ROBOT) if m.jnt_type[j] != free]
        self.joint_qadr = m.jnt_qposadr[joints].astype(np.int64)
        self.joint_dofadr = m.jnt_dofadr[joints].astype(np.int64)
        self.actuators = _entity_ids(m, obj.mjOBJ_ACTUATOR, m.nu, ROBOT)
        assert len(joints) == NJ and (m.actuator_trnid[self.actuators, 0] == joints).all()
        self.link_bodies = _entity_ids(m, obj.mjOBJ_BODY, m.nbody, ROBOT, LINK_NAMES)  # the 21 tracked links
        self.bump_bodies = _entity_ids(m, obj.mjOBJ_BODY, m.nbody, ROBOT, BUMP_BODIES)
        # Dex-Supermimic's wrench input: the robot entity's bodies (mocap base, hand, mount), then the pen
        self.wrench_bodies = np.append(_entity_ids(m, obj.mjOBJ_BODY, m.nbody, ROBOT), self.pen_body)
        self.mocap_id = int(m.body_mocapid[m.body(ROBOT + "mocap_base").id])


# ------------------------------------------------------------------ the events
class PenEvents:
    """Startup randomization, start sampling, resets, disturbances and the freeze of the pen-spin task for one batch.

    ``model``: supermimic_mlx.dex.scene.build_model("hand2-pen-spin"); ``batch``: its mujoco.batch.Batch with
    ``num_envs`` simulations; ``store``: the recipe's ClipStore on the mount; ``task_cfg``: the freeze parameters (the
    task model's PenCfg); ``randomize=False``: upstream's play mode."""

    def __init__(self, model: mujoco.MjModel, batch, num_envs: int, rng: np.random.Generator, store: ClipStore,
                 cfg: PenEventsCfg | None = None, randomize: bool = True, task_cfg: PenCfg | None = None):  # fmt: skip
        if batch.nsim != num_envs:
            raise ValueError(f"batch has {batch.nsim} simulations, not {num_envs}")
        self.model, self.batch, self.N, self.rng, self.store = model, batch, num_envs, rng, store
        self.cfg = c = cfg if cfg is not None else PenEventsCfg()
        self.task_cfg = task_cfg if task_cfg is not None else PenCfg()
        self.randomize = randomize
        self.ix = ix = _PenIndex(model)
        if len(c.bump_force_scale) != len(ix.bump_bodies):
            raise ValueError("bump_force_scale needs one value per fingertip link")
        self.default = {k: np.array(getattr(model, k)) for k in (
            "geom_friction", "geom_size", "geom_solref", "geom_solimp", "body_ipos", "body_mass", "body_inertia",
            "body_iquat", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "dof_armature",
            "dof_frictionloss", "dof_damping")}  # fmt: skip
        b, N = batch, num_envs
        self.qpos, self.qvel, self.xfrc = b.bind("qpos"), b.bind("qvel"), b.bind("xfrc_applied")
        self.mocap_pos, self.mocap_quat = b.bind("mocap_pos"), b.bind("mocap_quat")
        if randomize:  # a derived field: bound before any call, so it holds the last substep's start
            self._xquat = b.bind("xquat")
        # start-frame bins (commands.py _configure_adaptive_sampling_bins, kernel size 1) and their failure scores
        self.bin_clip, self.bin_first = store.bins(c.bin_frames)
        self.bin_stop = np.minimum(self.bin_first + c.bin_frames, np.maximum(store.clip_len - 1, 1)[self.bin_clip])
        self.bin_count = np.bincount(self.bin_clip, minlength=len(store.clip_len))
        self.bin_offset = np.concatenate(([0], np.cumsum(self.bin_count)[:-1]))
        self.bin_scores = np.zeros(len(self.bin_clip))
        self._pending = np.zeros((2, len(self.bin_clip)))  # trials, failures since the last fold
        self._steps_since_fold = 0
        # per world: the episode's clip and start time (negative while holding), the freeze, the pulse, the bumps
        self.clip, self.start_time = np.zeros(N, np.int64), np.zeros(N, np.int64)
        self.frozen, self.freeze_left = np.zeros((N, NJ), bool), np.zeros(N, np.int64)
        self._pulse_force, self._pulse_torque = np.zeros((N, 3)), np.zeros((N, 3))
        self._pulse_on, self._pulse_left, self._pulse_decay = np.zeros(N, bool), np.zeros(N), np.ones(N)
        nb = len(ix.bump_bodies)
        self._bump_force, self._bump_torque = np.zeros((N, nb, 3)), np.zeros((N, nb, 3))
        self._bump_on, self._bump_left, self._bump_wait = np.zeros((N, nb), bool), np.zeros((N, nb)), np.zeros((N, nb))
        self._bump_scale = np.broadcast_to(np.asarray(c.bump_force_scale, np.float64), (N, nb))
        rb = [model.geom_rbound[model.geom_bodyid == i].max() for i in ix.bump_bodies]
        self._bump_radius = np.broadcast_to(c.bump_offset_scale * np.asarray(rb), (N, nb))
        self._gravity = float(np.linalg.norm(model.opt.gravity))
        # startup draws: identity until startup()
        na = len(ix.actuators)
        self.com_offset, self.pen_alpha = np.zeros((N, 3)), np.zeros((N, 1))
        shaft = model.geom_size[ix.pen_geoms[0]]
        self.pen_diameter, self.pen_length = np.full(N, 2 * shaft[0]), np.full(N, 2 * shaft[1] + _ENDS)
        self.kp_scale, self.kd_scale = np.ones((N, na)), np.ones((N, na))
        self._encoder_bias = np.zeros((N, NJ))
        self.link_alpha, self.link_stretch = np.zeros((N, len(ix.link_bodies))), np.zeros((N, len(ix.link_bodies), 3))

    # ---------------------------------------------------------------- startup
    def startup(self) -> None:
        """Every startup event once per world, in upstream's order, from the compiled defaults; then mj_setConst per
        world, which also rebuilds each body's bounding-volume tree in its new inertial frame (CPU MuJoCo's midphase
        reads the pen's tree: without it a longer pen's end boxes miss contacts)."""
        if not self.randomize:
            return
        c, ix, d, N, b, rng = self.cfg, self.ix, self.default, self.N, self.batch, self.rng
        u = lambda r, shape: rng.uniform(r[0], r[1], shape)  # noqa: E731
        lu = lambda r, shape: np.exp(rng.uniform(math.log(r[0]), math.log(r[1]), shape))  # noqa: E731
        pen, g, a, dof = ix.pen_body, ix.contact_geoms, ix.actuators, ix.joint_dofadr
        # object_com_axial, object_com_radial (dr.body_com_offset: add to the default)
        self.com_offset = np.concatenate((u(c.com_axial_range, (N, 1)), u(c.com_radial_range, (N, 2))), -1)
        ipos = b.expand("body_ipos")
        ipos[:, pen] = d["body_ipos"][pen] + self.com_offset
        # robot_friction (abs, log-uniform, sliding), robot_torsional_friction (scale, log-uniform): per geom
        fr = b.expand("geom_friction")
        fr[:, g, 0] = lu(c.friction_range, (N, len(g)))
        fr[:, g, 1] = d["geom_friction"][g, 1] * lu(c.torsional_range, (N, len(g)))
        # contact_params (randomize_contact_params): solref time constant / damping ratio, solimp width / dmin
        s = np.stack([u(r, N) for r in (c.timeconst_range, c.dampratio_range, c.width_range, c.dmin_range)], -1)
        solref, solimp = b.expand("geom_solref"), b.expand("geom_solimp")
        solref[:, g, 0] = d["geom_solref"][g, 0] * s[:, 0:1]
        solref[:, g, 1] = d["geom_solref"][g, 1] * s[:, 1:2]
        solimp[:, g, 2] = d["geom_solimp"][g, 2] * s[:, 2:3]
        solimp[:, g, 0] = d["geom_solimp"][g, 0] * s[:, 3:4]
        # object_mass (dr.pseudo_inertia, density only): from the default inertial, so the COM drawn above is lost
        mass, inertia, iquat = b.expand("body_mass"), b.expand("body_inertia"), b.expand("body_iquat")
        self.pen_alpha = u(c.pen_alpha_range, (N, 1))
        mass[:, [pen]], ipos[:, [pen]], inertia[:, [pen]], iquat[:, [pen]] = pseudo_inertia(
            *(d[k][[pen]] for k in ("body_mass", "body_ipos", "body_inertia", "body_iquat")), self.pen_alpha
        )
        # pd_gains (position actuators: kp = gainprm[0] = -biasprm[1], kd = -biasprm[2])
        self.kp_scale, self.kd_scale = lu(c.kp_range, (N, len(a))), lu(c.kd_range, (N, len(a)))
        gp, bp = b.expand("actuator_gainprm"), b.expand("actuator_biasprm")
        gp[:, a, 0] = d["actuator_gainprm"][a, 0] * self.kp_scale
        bp[:, a, 1] = d["actuator_biasprm"][a, 1] * self.kp_scale
        bp[:, a, 2] = d["actuator_biasprm"][a, 2] * self.kd_scale
        # encoder_bias (read by the controller and the observations)
        self._encoder_bias = u(c.encoder_bias_range, (N, NJ))
        # robot_link_inertial (dr.pseudo_inertia: density and axis stretch, per link)
        L = ix.link_bodies
        self.link_alpha = u(c.link_alpha_range, (N, len(L)))
        self.link_stretch = u(c.link_stretch_range, (N, len(L), 3))
        mass[:, L], ipos[:, L], inertia[:, L], iquat[:, L] = pseudo_inertia(
            *(d[k][L] for k in ("body_mass", "body_ipos", "body_inertia", "body_iquat")),
            self.link_alpha,
            self.link_stretch,
        )
        # robot_dof_armature (scale, log-uniform), robot_joint_friction (scale, uniform)
        b.expand("dof_armature")[:, dof] = d["dof_armature"][dof] * lu(c.armature_range, (N, len(dof)))
        b.expand("dof_frictionloss")[:, dof] = d["dof_frictionloss"][dof] * u(c.frictionloss_range, (N, len(dof)))
        # robot_effort_limits (XmlActuator: both ends of actuator_forcerange, one scale per actuator)
        b.expand("actuator_forcerange")[:, a] = d["actuator_forcerange"][a] * u(c.effort_range, (N, len(a)))[..., None]
        # pen_dimensions (last: spreads each world's mass over its drawn pen)
        self.pen_diameter, self.pen_length = u(c.pen_diameter_range, N), u(c.pen_length_range, N)
        self._pen_dimensions(self.pen_diameter / 2, self.pen_length)
        b.set_const()

    def _pen_dimensions(self, radius: np.ndarray, length: np.ndarray) -> None:
        """randomize_pen_dimensions: shaft radius and half-length, the boxes moved to the ends (sizes kept), bounds
        recomputed; inertia of the world's current mass over the new pen, principal frame = body frame."""
        b, ix = self.batch, self.ix
        sh, bot, top = ix.pen_geoms
        size, pos = b.expand("geom_size"), b.expand("geom_pos")
        end = length / 2 - _BOX[2] / 2
        size[:, sh, 0], size[:, sh, 1] = radius, (length - _ENDS) / 2
        pos[:, bot, 0], pos[:, top, 0] = -end, end
        rb, half = geom_bounds(self.model.geom_type[ix.pen_geoms], size[:, ix.pen_geoms])
        b.expand("geom_rbound")[:, ix.pen_geoms] = rb
        b.expand("geom_aabb")[:, ix.pen_geoms, 3:6] = half
        pen = ix.pen_body
        axial, transverse = pen_inertia(radius, length, b.expanded("body_mass")[:, pen])
        b.expand("body_inertia")[:, pen] = np.stack((axial, transverse, transverse), -1)
        b.expand("body_iquat")[:, pen] = (1.0, 0.0, 0.0, 0.0)

    # ---------------------------------------------------------------- the simulator context
    def _field(self, name: str) -> np.ndarray:
        v = self.batch.expanded(name)
        if v is not None:
            return v
        m = getattr(self.model, name)
        return np.broadcast_to(m, (self.N,) + m.shape)

    def _gain_ratios(self) -> tuple[np.ndarray, np.ndarray]:
        a, d = self.ix.actuators, self.default
        kp = self._field("actuator_gainprm")[:, a, 0] / np.maximum(d["actuator_gainprm"][a, 0], 1e-8)
        kd = self._field("actuator_biasprm")[:, a, 2] / np.minimum(d["actuator_biasprm"][a, 2], -1e-8)  # -kd: the sign
        return kp, kd

    def summary_ratios(self) -> np.ndarray:
        """(N, 6) float32, dr_params_privileged over the pen task's geoms: friction (mean over the 26 contact geoms),
        pen mass, Kp, Kd (means over the actuators), joint damping (mean over the joints: 0.7), pen size (mean over the
        3 pen geoms' 9 size entries: 8/9 at the nominal pen)."""
        ix, d, N = self.ix, self.default, self.N
        g, pen, dof = ix.contact_geoms, ix.pen_body, ix.joint_dofadr
        fr = self._field("geom_friction")[:, g, 0] / np.maximum(d["geom_friction"][g, 0], 1e-8)
        ms = self._field("body_mass")[:, pen] / max(float(d["body_mass"][pen]), 1e-8)
        kp, kd = self._gain_ratios()
        dmp = self._field("dof_damping")[:, dof] / np.maximum(d["dof_damping"][dof], 1e-8)
        sz = self._field("geom_size")[:, ix.pen_geoms] / np.maximum(d["geom_size"][ix.pen_geoms], 1e-8)
        cols = (fr.mean(-1), ms, kp.mean(-1), kd.mean(-1), dmp.mean(-1), sz.reshape(N, -1).mean(-1))
        return np.stack(cols, -1).astype(np.float32)

    def gain_ratios(self) -> np.ndarray:
        """(N, 40) float32: the 20 Kp ratios, then the 20 Kd ratios, in actuator order."""
        return np.concatenate(self._gain_ratios(), -1).astype(np.float32)

    def context(self) -> np.ndarray:
        """(N, 46) float32: summary_ratios() then gain_ratios()."""
        return np.concatenate((self.summary_ratios(), self.gain_ratios()), -1)

    def encoder_bias(self) -> np.ndarray:
        """(N, 20): per-joint encoder offsets (observed q = q + bias; executed target = target - bias)."""
        return self._encoder_bias

    def effort_limits(self) -> np.ndarray:
        """(N, 20): each world's actuator force limits (the overcurrent term's normalizer, memory "limits")."""
        return np.array(self._field("actuator_forcerange")[:, self.ix.actuators, 1])

    def level(self, step_counter: int) -> float:
        return curriculum_level(step_counter, self.cfg.curriculum_warmup_steps, self.cfg.curriculum_total_steps)

    # ---------------------------------------------------------------- start sampling and failure scores
    def sampling_probabilities(self) -> np.ndarray:
        """Per bin: uniform_mix / bins + (1 - uniform_mix) x score / sum(scores) (uniform while every score is 0)."""
        s = self.bin_scores
        uniform = np.full(len(s), 1.0 / len(s))
        total = s.sum()
        prop = s / max(total, np.finfo(np.float32).eps) if total > 0 else uniform
        return self.cfg.uniform_mix * uniform + (1.0 - self.cfg.uniform_mix) * prop

    def sample_starts(self, ids) -> Starts:
        """Starts for len(ids) resets (prepare_reset): a bin from sampling_probabilities(), a uniform frame inside it;
        then with probability 0.15 the clip's first frame held U{25 .. 150} steps instead. Play: a uniform clip from
        frame 0 after a 50-step hold."""
        n, c, rng = len(np.asarray(ids)), self.cfg, self.rng
        if not self.randomize:
            return Starts(rng.integers(0, len(self.store.clip_len), n), np.zeros(n, np.int64),
                          np.full(n, c.play_hold_steps, np.int64))  # fmt: skip
        p = self.sampling_probabilities()
        k = rng.choice(len(p), n, p=p / p.sum())
        t0 = self.bin_first[k] + (rng.random(n) * (self.bin_stop[k] - self.bin_first[k])).astype(np.int64)
        held = rng.random(n) < c.hold_prob
        lo, hi = c.hold_steps
        hold = np.where(held, rng.integers(lo, hi + 1, n), 0)
        return Starts(self.bin_clip[k], np.where(held, 0, t0), hold)

    def _bin_at(self, clip: np.ndarray, t: np.ndarray) -> np.ndarray:
        t = np.minimum(np.maximum(t, 0), np.maximum(self.store.clip_len[clip] - 2, 0))
        return self.bin_offset[clip] + np.minimum(t // self.cfg.bin_frames, self.bin_count[clip] - 1)

    def report_failures(self, ids, t, failed) -> None:
        """Outcomes of the episodes that end this step (_record_bin_outcomes): ids, their clip time ``t`` as the
        step's terminations read it (start time + episode length), ``failed`` (a drop) or not (reference_end / time
        out); leave out numerically unstable episodes (no outcome upstream). Each episode is one trial in every bin
        from its start bin to its last; the last takes the outcome. Call every control step (empty arrays when nothing
        ended), before the step's resets. Every 40 steps the outcomes fold into the scores, score <- w score + (1 - w)
        failures / trials with w = 0.99^trials; upstream folds after that step's resets, so the fold of the 40th call
        is applied at the start of the next one. Play: nothing (uniform sampling)."""
        if not self.randomize:
            return
        if self._steps_since_fold >= self.cfg.update_steps:
            counts, fails = self._pending
            hit = counts > 0
            w = self.cfg.ema_decay ** counts[hit]
            self.bin_scores[hit] = w * self.bin_scores[hit] + (1.0 - w) * fails[hit] / counts[hit]
            self._pending[:] = 0.0
            self._steps_since_fold = 0
        ids = np.asarray(ids, np.int64)
        if len(ids):
            nb, clip = len(self.bin_scores), self.clip[ids]
            first, last = self._bin_at(clip, self.start_time[ids]), self._bin_at(clip, np.asarray(t, np.int64))
            entered = np.bincount(first, minlength=nb + 1) - np.bincount(last + 1, minlength=nb + 1)
            self._pending[0] += np.cumsum(entered)[:nb]
            self._pending[1] += np.bincount(last, weights=np.asarray(failed, np.float64), minlength=nb)
        self._steps_since_fold += 1

    # ---------------------------------------------------------------- reset
    def reset(self, ids, starts: Starts, step_counter: int) -> dict[str, np.ndarray]:
        """Reset worlds ``ids`` (in the order of ``starts``) onto their start frames (reset_to_reference_state), as
        mjlab's _reset_idx: MuJoCo reset (clears velocities, controls, xfrc_applied and the warm start), the palm on its
        mount, the hand joints and their velocities from the frame, the pen's pose and world velocities from it (zero
        velocities while holding) with a slide U(+-2 cm) along the shaft and a roll U(+-20 deg) about it, x the level;
        then the freeze and wrench states of these worlds are cleared and each bump clock gets a random phase. Does not
        run mj_forward. Returns ids, clip, time (= t0 - hold), start / length (flat ClipStore frames), frame, joint_pos,
        joint_vel, pen_pos, pen_quat, pen_lin_vel, pen_ang_vel (world), slide, roll."""
        ids = np.asarray(ids)
        ids = np.flatnonzero(ids) if ids.dtype == bool else ids.astype(np.int64)
        assert len(np.unique(ids)) == len(ids), "ids must be unique"
        ix, st, rng, c, n = self.ix, self.store, self.rng, self.cfg, len(ids)
        clip, t0, hold = (np.asarray(x, np.int64) for x in starts)
        time = t0 - hold
        frame = st.index(clip, np.maximum(time, 0))
        moving = (time >= 0)[:, None].astype(np.float64)
        level = self.level(step_counter) if self.randomize else 0.0
        if n:
            self.batch.reset(ids, stage=mujoco.mjtStage.mjSTAGE_NONE)
        self.mocap_pos[ids, ix.mocap_id] = A.PEN_MOUNT_POS
        self.mocap_quat[ids, ix.mocap_id] = A.PEN_MOUNT_QUAT
        q, qd = st.qpos[frame].astype(np.float64), st.qvel[frame] * moving
        self.qpos[ids[:, None], ix.joint_qadr[None, :]] = q
        self.qvel[ids[:, None], ix.joint_dofadr[None, :]] = qd
        pos, quat = st.pen_pos[frame].astype(np.float64), st.pen_quat[frame].astype(np.float64)
        slide = rng.uniform(c.slide_range[0] * level, c.slide_range[1] * level, n)
        roll = rng.uniform(c.roll_range[0] * level, c.roll_range[1] * level, n)
        pos = pos + nprot.quat_to_mat(quat)[:, :, 0] * slide[:, None]
        quat = quat_mul(quat, np.stack((np.cos(roll / 2), np.sin(roll / 2), np.zeros(n), np.zeros(n)), -1))
        quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True) * np.where(quat[:, :1] < 0, -1.0, 1.0)  # quat_unique
        lin, ang = st.pen_lin_vel[frame] * moving, st.pen_ang_vel[frame] * moving
        a, v = ix.pen_qadr, ix.pen_dofadr
        self.qpos[ids, a : a + 3] = pos
        self.qpos[ids, a + 3 : a + 7] = quat
        self.qvel[ids, v : v + 3] = lin
        self.qvel[ids, v + 3 : v + 6] = np.einsum("nji,nj->ni", nprot.quat_to_mat(quat), ang)  # world -> body frame
        self.clip[ids], self.start_time[ids] = clip, time
        self.frozen[ids], self.freeze_left[ids] = False, 0
        self._pulse_force[ids], self._pulse_torque[ids] = 0.0, 0.0
        self._pulse_on[ids], self._pulse_left[ids], self._pulse_decay[ids] = False, 0.0, 1.0
        self._bump_force[ids], self._bump_torque[ids], self._bump_on[ids], self._bump_left[ids] = 0.0, 0.0, False, 0.0
        self._bump_wait[ids] = rng.random((n, len(ix.bump_bodies))) * c.bump_cooldown_s[1]
        return dict(ids=ids, clip=clip, time=time, start=st.clip_start[clip], length=st.clip_len[clip], frame=frame,
                    joint_pos=q, joint_vel=qd, pen_pos=pos, pen_quat=quat, pen_lin_vel=lin, pen_ang_vel=ang,
                    slide=slide, roll=roll)  # fmt: skip

    # ---------------------------------------------------------------- disturbances and the freeze
    def disturb(self, step_counter: int, age) -> np.ndarray:
        """The step-mode events, once per control step after the physics and rewards and before the resets: the pen's
        wrench pulse and the fingertip bumps, written to xfrc_applied (they act during the next step's physics; a reset
        clears its world's). age (N,): control steps since each world's reset, this one included. Returns the wrench
        (N, 29, 6) (force, torque) of the robot entity's 28 bodies then the pen: Dex-Supermimic's world-model input."""
        if self.randomize:
            level = self.level(step_counter)
            self._pulses(level, np.asarray(age))
            self._bumps(level)
        return self.xfrc[:, self.ix.wrench_bodies].copy()

    def _pulses(self, level: float, age: np.ndarray) -> None:
        """apply_object_disturbance_wrench: after 1 s of an episode, alternating pulses and silences per world. A pulse
        draws mult ~ U(1, 2): force mult g level x mass along a random direction, torque I_world alpha with |alpha| =
        mult / 2 x 375 level along another; it decays by 0.02^(dt / D) per step over its D ~ U(0.2, 0.4) s; silences
        last U(0.5, 1.2) s. The principal frame is read from the stale xquat."""
        c, dt, rng, pen = self.cfg, self.cfg.step_dt, self.rng, self.ix.pen_body
        warm = age * dt < c.pulse_warmup_s
        live = ~warm
        self._pulse_left[live] -= dt
        expired = live & (self._pulse_left <= 0.0)
        was = self._pulse_on.copy()
        cont = was & live
        self._pulse_force[cont] *= self._pulse_decay[cont, None]
        self._pulse_torque[cont] *= self._pulse_decay[cont, None]
        on = np.flatnonzero(expired & ~was)
        if len(on):
            k, (lo, hi) = len(on), c.pulse_grav_mult_range
            mult = rng.random(k) * (hi - lo) + lo
            mass = self._field("body_mass")[on, pen]
            self._pulse_force[on] = _unit(rng, k) * (mult * self._gravity * level * mass)[:, None]
            R = nprot.quat_to_mat(quat_mul(self._xquat[on, pen], self._field("body_iquat")[on, pen]))
            target = _unit(rng, k) * (mult / max(hi, 1e-6) * c.pulse_angular_accel * level)[:, None]
            inertia = self._field("body_inertia")[on, pen]
            self._pulse_torque[on] = np.einsum("nij,nj->ni", R, inertia * np.einsum("nji,nj->ni", R, target))
            self._pulse_on[on] = True
            D = rng.uniform(c.pulse_active_s[0], c.pulse_active_s[1], k)
            self._pulse_left[on] = D
            self._pulse_decay[on] = c.pulse_decay_to ** (dt / np.maximum(D, dt))
        off = np.flatnonzero(expired & was)
        if len(off):
            self._pulse_force[off], self._pulse_torque[off], self._pulse_on[off] = 0.0, 0.0, False
            self._pulse_left[off] = rng.uniform(c.pulse_silence_s[0], c.pulse_silence_s[1], len(off))
        self.xfrc[:, pen, :3] = np.where(warm[:, None], 0.0, self._pulse_force)
        self.xfrc[:, pen, 3:] = np.where(warm[:, None], 0.0, self._pulse_torque)

    def _bumps(self, level: float) -> None:
        """apply_link_random_force: each (world, fingertip) cell on its own clock. A bump: force U(0, 4) g level x mass
        x {2.8 thumb, 1.6} along a random direction, at a point uniform in a ball of 0.9 x the link's bounding radius
        (torque = offset x force), held U(0.1, 0.3) s, then U(0.5, 1.5) s off."""
        c, dt, rng = self.cfg, self.cfg.step_dt, self.rng
        on, left, wait = self._bump_on, self._bump_left, self._bump_wait
        left[on] -= dt
        ended = on & (left <= 0.0)
        if ended.any():
            self._bump_force[ended], self._bump_torque[ended], on[ended], left[ended] = 0.0, 0.0, False, 0.0
            wait[ended] = rng.uniform(c.bump_cooldown_s[0], c.bump_cooldown_s[1], int(ended.sum()))
        wait[~on] -= dt
        fire = ~on & (wait <= 0.0)
        if fire.any():
            k, (lo, hi) = int(fire.sum()), c.bump_grav_mult_range
            mult = (rng.random(k) * (hi - lo) + lo) * level
            mass = self._field("body_mass")[:, self.ix.bump_bodies][fire]
            force = _unit(rng, k) * (mult * self._gravity * mass * self._bump_scale[fire])[:, None]
            offset = _unit(rng, k) * (rng.random(k) ** (1.0 / 3.0) * self._bump_radius[fire])[:, None]
            self._bump_force[fire], self._bump_torque[fire] = force, np.cross(offset, force)
            left[fire] = rng.uniform(c.bump_duration_s[0], c.bump_duration_s[1], k)
            on[fire] = True
            wait[fire] = rng.uniform(c.bump_cooldown_s[0], c.bump_cooldown_s[1], k)
        self.xfrc[:, self.ix.bump_bodies, :3] = self._bump_force
        self.xfrc[:, self.ix.bump_bodies, 3:] = self._bump_torque

    def freeze(self, step_counter: int, age) -> Freeze:
        """The action freeze of each world for this step (freeze_step at this level), at the start of the step; a reset
        clears the world's freeze. Store ``frozen`` / ``freeze_left`` in the memory and pass ``applied`` to the
        controller. age (N,): control steps since the reset, before this step. Play: never."""
        if not self.randomize:
            z = np.zeros((self.N, NJ), bool)
            return Freeze(z, np.zeros(self.N, np.int64), z.copy())
        f = freeze_step(self.frozen, self.freeze_left, age, self.level(step_counter), self.rng, self.task_cfg)
        self.frozen, self.freeze_left = f.frozen, f.freeze_left
        return Freeze(f.frozen.copy(), f.freeze_left.copy(), f.applied)
