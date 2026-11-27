# SPDX-License-Identifier: Apache-2.0
# Port of the reorient task's events and curricula from wuji-mjlab 5fcc711 (tasks/reorient/reorient_terms.py
# build_reorient_events / build_reorient_curriculum, mdp/event_impl/{randomization,reset,joint_reset,disturbance}.py,
# mdp/curriculums.py, mdp/runtime_state.py, mdp/observations.dr_params_privileged; Copyright 2026 Wuji Technology Co.,
# Ltd.) and of the mjlab 1.6.0 pieces they use (envs/mdp/dr: geom_friction, pd_gains, joint_armature, encoder_bias,
# body_mass, body_com_offset, geom._recompute_geom_bounds; managers/event_manager: startup / reset / interval modes;
# Copyright 2025, The mjlab Developers). Both Apache-2.0.
"""Simulator-side events of the Hand 2 cube reorientation task on mujoco.batch: startup domain randomization, reset
events, the interval velocity push on the cube, and the success and adaptive-episode curricula.

Interface (one instance per training or evaluation batch; NumPy, CPU)::

    ev = ReorientEvents(model, batch, num_envs, rng, ReorientEventsCfg(control_hz=50, max_common_steps=T))
    ev.startup()                       # once: per-world model fields (Batch.expand), then Batch.set_const()
    ev.reset(np.arange(num_envs))      # mocap pitch, joints, cube pose; caches and interval timers cleared
    loop:
        batch.step(nstep=decimation)   # stage NONE: the push reads the last substep's derived fields, as upstream
        push = ev.disturbance(step_counter, episode_len)   # interval event, before the resets of this step
        ev.curriculum.update(goal_reach_count[ids], episode_len[ids], terminated[ids])   # ended episodes, then
        ev.reset(ids)

- ``startup()`` stores the draws (``friction_scale``, ``object_size_scale``, ``object_mass_scale``, ``kp_scale``,
  ``kd_scale``, ``armature_scale``, ``link_mass_scale``, ...) and writes the fields. ``summary_ratios()`` (N, 6),
  ``gain_ratios()`` (N, 40: Kp ratios then Kd ratios, actuator order) and ``context()`` (N, 46, both) are read back
  from the per-world fields as upstream's ``dr_params_privileged`` and Dex-Supermimic's simulator reader do;
  ``encoder_bias()`` (N, 20) is the joint encoder offset (mjlab: observed q = q + bias, executed target = target - bias).
- ``reset(ids)`` returns the written joint positions, palm (mocap) pose and cube pose of those worlds. It does not run
  mj_forward: call ``batch.forward(ids)`` if derived fields are read before the next step.
- ``disturbance()`` returns the masks and the change it made to the cube's world-frame linear and angular velocity
  (``dlin_w``, ``dang_w``); Dex-Supermimic's ``push = next_x - x1`` is zero but for the cube velocity slots of the
  palm-frame state, ``R_palm^T dlin_w`` and ``R_palm^T dang_w``. ``pert_dir`` (N, 3) and ``pert_vel`` (N, 6) are the
  world-frame disturbance caches (``perturbation_direction`` / ``perturbation_velocity``).
- ``randomize=False`` is upstream's play mode: no startup randomization (all ratios 1, damping ratio 0), no interval
  push (caches stay zero); the reset events (pitch, joints, cube pose) still randomize, as upstream keeps them.

Upstream behaviours kept on purpose (see each method): the joint-damping ratio is 0 in every world (Hand 2 has no
joint damping, and upstream divides by max(0, 1e-8)); object size does not change object mass or inertia (two
independent events, no density); the push replaces the cube's velocity by the one at the start of the last physics
substep plus the push (mjlab's events read derived quantities one substep stale); the adaptive curriculum's push scale
is the level as of its last update (mjlab reads the curriculum manager's stored state); the success curriculum is
only reported, no task term reads it.

The cube's COM offset acts as in upstream's MuJoCo Warp, which keeps the compiled diagonal-only mass-matrix layout of
the cube and so drops the offset's translation-rotation coupling (see startup()); exact rigid-body physics needs the
cube compiled with simple = 0.

Not reproduced exactly: the random streams (NumPy instead of torch; same distributions, different samples);
``stat.meaninertia`` (the solver's tolerance scale) stays at its compiled value in every world (mujoco.batch keeps no
per-world statistics), where MuJoCo Warp's set_const shares world 0's recomputed value with all worlds; body
bounding volumes (``bvh_aabb``) keep their compiled values (with one colliding geom per body MuJoCo never reads them;
checked in tests/test_dex_events.py).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from .. import nprot
from . import assets as A
from .scene import SETUPS

# ------------------------------------------------------------------ upstream term parameters (reorient_terms.py; the
# geoms of contact_params_palm_thumb / contact_params_fingers differ per hand: supermimic_mlx.dex.scene.SETUPS)
ROBOT, OBJECT = "robot/", "object/"
ROBOT_FRICTION_GEOMS = (".*palm_.*", ".*finger.*_col")  # robot_friction, and the friction ratio of dr_params
ROBOT_GEOM_SIZE_GEOMS = (r".*finger[1-5]_link[2-3]_col",)  # HAND1_GEOM_SIZE_DR_GEOMS (both hands: capsules)
ROBOT_PITCH_RANGE = (-0.4, 0.1)
JOINT_RESET_RANGES = ((".*_joint1", (-0.3, -0.1)), (".*_joint2", (0.0, 0.0)), (".*_joint3", (-0.3, -0.1)),
                      (".*_joint4", (-0.3, -0.1)))  # fmt: skip
DR_PARAM_NAMES = ("friction_ratio", "object_mass_ratio", "kp_ratio", "kd_ratio", "joint_damping_ratio", "object_size_ratio")
_DECIMATION = {50: 2, 20: 5}  # 10 ms physics steps (reorient MujocoCfg); the 50 Hz recipe sets decimation 2
_EPISODE_TARGET_STEPS = {50: 2000, 20: 800}  # adaptive_episode target_steps (800 x 2.5 in the 50 Hz recipe)


@dataclass(frozen=True)
class ReorientEventsCfg:
    """Event and curriculum parameters of the Hand 2 reorient task at Dex-Supermimic's 50 Hz recipe (Wuji's
    WujiHand2_Reorient_50Hz; term by term as in data/dex/hand2-reorient_task_cfg.txt). The only step-counted parameter
    among them is the adaptive curriculum's target_steps (2000 at 50 Hz, 800 in the 20 Hz defaults); the interval
    push is timed in seconds and ticks by step_dt = physics_dt * decimation."""

    control_hz: int = 50
    decimation: int | None = None  # physics substeps per control step; None: 2 at 50 Hz, 5 at 20 Hz
    physics_dt: float = 0.01
    # startup (in upstream's order)
    object_com_range: tuple[float, float] = (-0.003, 0.003)  # object_com: dr.body_com_offset, add, per axis
    robot_friction_range: tuple[float, float] = (0.7, 1.3)  # robot_friction: dr.geom_friction, scale, axis 0, per geom
    robot_geom_size_range: tuple[float, float] = (0.97, 1.03)  # robot_geom_size: one scale per world
    pad_timeconst_range: tuple[float, float] = (1.0, 2.0)  # contact_params_palm_thumb (solref / solimp scales)
    pad_dampratio_range: tuple[float, float] = (0.8, 1.2)
    pad_width_range: tuple[float, float] = (2.0, 5.0)
    pad_dmin_range: tuple[float, float] = (0.5, 1.0)
    finger_timeconst_range: tuple[float, float] = (1.0, 2.0)  # contact_params_fingers
    finger_dampratio_range: tuple[float, float] = (0.8, 1.2)
    finger_width_range: tuple[float, float] = (1.0, 2.0)
    finger_dmin_range: tuple[float, float] = (0.5, 1.0)
    object_size_range: tuple[float, float] = (0.85, 1.15)  # object_size: one scale per world
    object_mass_range: tuple[float, float] = (0.4, 1.6)  # object_mass: mass and inertia, one scale
    kp_range: tuple[float, float] = (0.75, 1.5)  # pd_gains: log-uniform scale per actuator
    kd_range: tuple[float, float] = (0.5, 2.0)
    armature_range: tuple[float, float] = (0.75, 1.3)  # robot_dof_armature: scale per dof
    encoder_bias_range: tuple[float, float] = (-0.01, 0.01)  # encoder_bias: per joint
    link_inertia_range: tuple[float, float] = (0.4, 1.5)  # robot_link_inertia: per body and principal axis
    link_mass_range: tuple[float, float] = (0.4, 1.5)  # robot_link_mass: dr.body_mass, scale per body (inertia kept)
    # reset
    robot_pitch_range: tuple[float, float] = ROBOT_PITCH_RANGE
    joint_reset_ranges: tuple = JOINT_RESET_RANGES  # abs offsets added to the default pose, clipped to soft limits
    cube_pos_noise: float = 0.01
    # interval push (object_disturbance_force)
    interval_range_s: tuple[float, float] = (0.6, 1.8)
    min_speed: float = 0.05
    max_speed: float = 0.15
    warmup_time_s: float = 3.0
    warmup_frac: float = 0.05
    rampup_frac: float = 0.80
    use_time_ramp: bool = True
    max_common_steps: int | None = None  # the trainer's total control steps (Dex-Supermimic: warmup + iters / utd)
    stale_push_velocity: bool = True  # upstream: the push adds to the velocity of one physics substep earlier
    # curricula
    count_threshold: int = 3
    delta_per_loop: float = 0.08
    target_steps: int | None = None  # None: 2000 at 50 Hz, 800 at 20 Hz
    inc_rate: float = 0.1
    dec_rate: float = 0.2
    min_scale: float = 0.05
    drop_gamma: float = 1.0
    # mjlab ArticulationCfg of the Hand 2
    soft_joint_pos_limit_factor: float = A.SOFT_JOINT_POS_LIMIT_FACTOR

    def __post_init__(self):
        if self.decimation is None:
            if self.control_hz not in _DECIMATION:
                raise ValueError(f"control_hz {self.control_hz}: give the decimation")
            object.__setattr__(self, "decimation", _DECIMATION[self.control_hz])
        if abs(self.physics_dt * self.decimation * self.control_hz - 1.0) > 1e-9:
            raise ValueError(f"{self.decimation} substeps of {self.physics_dt} s are not {self.control_hz} Hz")

    @property
    def step_dt(self) -> float:
        return self.physics_dt * self.decimation

    @property
    def episode_target_steps(self) -> int:
        if self.target_steps is not None:
            return self.target_steps
        if self.control_hz not in _EPISODE_TARGET_STEPS:
            raise ValueError(f"control_hz {self.control_hz}: give target_steps")
        return _EPISODE_TARGET_STEPS[self.control_hz]


# ------------------------------------------------------------------ helpers
def _entity_ids(m: mujoco.MjModel, objtype, count: int, prefix: str, patterns=None) -> np.ndarray:
    """Model ids of an entity's elements whose entity-relative name fully matches any pattern, in model order
    (mjlab SceneEntityCfg resolution, preserve_order=False). No patterns: all of the entity's elements."""
    out = []
    for i in range(count):
        name = mujoco.mj_id2name(m, objtype, i) or ""
        if not name.startswith(prefix):
            continue
        rel = name[len(prefix) :]
        if patterns is None or any(re.fullmatch(p, rel) for p in patterns):
            out.append(i)
    if not out:
        raise ValueError(f"no {objtype} of {prefix!r} matches {patterns}")
    return np.asarray(out, dtype=np.int64)


def geom_bounds(gtype: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounding-sphere radius and AABB half-sizes of primitive geoms from their sizes (mjlab _recompute_geom_bounds,
    which are MuJoCo's compile-time values). gtype: (G,), size: (..., G, 3)."""
    s0, s1, s2 = size[..., 0], size[..., 1], size[..., 2]
    G = mujoco.mjtGeom
    t = np.broadcast_to(gtype, s0.shape)
    known = np.isin(gtype, [G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_ELLIPSOID, G.mjGEOM_CYLINDER, G.mjGEOM_BOX])
    if not known.all():
        raise ValueError("geom size randomization supports primitive geoms only (sphere, capsule, ellipsoid, cylinder, box)")
    rb = np.select([t == G.mjGEOM_SPHERE, t == G.mjGEOM_CAPSULE, t == G.mjGEOM_ELLIPSOID, t == G.mjGEOM_CYLINDER],
                   [s0, s0 + s1, np.maximum(s0, np.maximum(s1, s2)), np.hypot(s0, s1)],
                   np.sqrt(s0 * s0 + s1 * s1 + s2 * s2))  # fmt: skip
    hx = s0
    hy = np.where((t == G.mjGEOM_ELLIPSOID) | (t == G.mjGEOM_BOX), s1, s0)
    hz = np.select([t == G.mjGEOM_SPHERE, t == G.mjGEOM_CAPSULE, t == G.mjGEOM_CYLINDER], [s0, s0 + s1, s1], s2)
    return rb, np.stack((hx, hy, hz), -1)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)  # fmt: skip


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", nprot.quat_to_mat(q), v)


def random_quat_uniform(rng: np.random.Generator, n: int) -> np.ndarray:
    """Uniform rotations (Shoemake), wxyz, with wuji_mjlab.utils.math.random_quat_uniform's component order."""
    u1, u2, u3 = rng.random((3, n))
    a, b = 2.0 * np.pi * u2, 2.0 * np.pi * u3
    s1, s2 = np.sqrt(1.0 - u1), np.sqrt(u1)
    return np.stack((s1 * np.sin(a), s1 * np.cos(a), s2 * np.sin(b), s2 * np.cos(b)), -1)


class _Index:
    """Model ids of everything the events touch."""

    def __init__(self, m: mujoco.MjModel, task: str = "hand2-reorient"):
        O = mujoco.mjtObj
        geoms = lambda pats: _entity_ids(m, O.mjOBJ_GEOM, m.ngeom, ROBOT, pats)  # noqa: E731
        self.friction_geoms = geoms(ROBOT_FRICTION_GEOMS)
        self.size_geoms = geoms(ROBOT_GEOM_SIZE_GEOMS)
        self.pad_geoms = geoms(tuple(re.escape(n) for n in SETUPS[task].soft_pad_geoms))
        self.finger_param_geoms = geoms(SETUPS[task].finger_contact_param_geoms)
        # every active collision geom of the hand, then of the cube (by body, as unnamed geoms count too): the friction
        # context of the released checkpoints (Dex-Supermimic's first commit, SimReader.collision_geom_ids)
        body = lambda g: mujoco.mj_id2name(m, O.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""  # noqa: E731
        self.collision_geoms = np.array([g for pre in (ROBOT, OBJECT) for g in range(m.ngeom)
                                         if body(g).startswith(pre) and (m.geom_contype[g] or m.geom_conaffinity[g])], np.int64)  # fmt: skip
        self.cube_geom = int(_entity_ids(m, O.mjOBJ_GEOM, m.ngeom, OBJECT, ("cube",))[0])
        self.cube_body = int(_entity_ids(m, O.mjOBJ_BODY, m.nbody, OBJECT, ("cube",))[0])
        self.robot_bodies = _entity_ids(m, O.mjOBJ_BODY, m.nbody, ROBOT)  # body_names=".*": mocap_base and the hand
        joints = [j for j in _entity_ids(m, O.mjOBJ_JOINT, m.njnt, ROBOT) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
        self.joints = np.asarray(joints)
        self.joint_names = [m.joint(j).name[len(ROBOT) :] for j in joints]
        self.joint_qadr = m.jnt_qposadr[joints].astype(np.int64)
        self.joint_dofadr = m.jnt_dofadr[joints].astype(np.int64)
        self.actuators = _entity_ids(m, O.mjOBJ_ACTUATOR, m.nu, ROBOT)
        cube_joint = m.joint(f"{OBJECT}cube_freejoint")
        self.cube_qadr, self.cube_dofadr = int(cube_joint.qposadr[0]), int(cube_joint.dofadr[0])
        mocap_body = m.body(f"{ROBOT}mocap_base").id
        self.mocap_id = int(m.body_mocapid[mocap_body])


# ------------------------------------------------------------------ curricula (mdp/curriculums.py)
class SuccessCurriculum:
    """reorient_success_curriculum: at each episode end the level moves by +/- delta_per_loop / num_envs, up when the
    episode reached at least ``count_threshold`` goals; clipped to [0, 1], starts at 0. Upstream only logs it (no
    reorient term reads it); Dex-Supermimic saves it in its checkpoints."""

    def __init__(self, num_envs: int, count_threshold: int = 3, delta_per_loop: float = 0.08):
        self.num_envs, self.count_threshold, self.delta_per_loop = num_envs, count_threshold, delta_per_loop
        self.level = 0.0

    def update(self, goal_reach_count) -> dict[str, float]:
        """goal_reach_count: goals reached in each episode that ends now (the command's goal_reach_count metric)."""
        n = np.asarray(goal_reach_count, dtype=np.float64).reshape(-1)
        if n.size == 0:
            return {"value": self.level}
        d = self.delta_per_loop / self.num_envs
        ok = n >= self.count_threshold
        delta = float(np.where(ok, d, -d).sum())
        self.level = float(min(max(self.level + delta, 0.0), 1.0))
        return {"value": self.level, "mean_goal_reach_count": float(n.mean()), "success_env_frac": float(ok.mean()),
                "delta": delta}  # fmt: skip

    def set_level(self, value: float) -> None:
        self.level = float(value)

    def state(self) -> dict[str, float]:
        return {"level": self.level}


class AdaptiveEpisodeCurriculum:
    """adaptive_episode_curriculum: an episode that lasts ``target_steps`` raises the level by inc_rate / num_envs, a
    drop (true termination, not a time-out) before it lowers it by dec_rate * (1 - steps / target)^drop_gamma /
    num_envs; clipped to [min_scale, 1], starts at min_scale. ``scale`` is what the interval push reads: upstream reads
    the curriculum manager's stored state, i.e. the level as of the last update, so a level set from outside (an
    evaluation, a checkpoint resume) reaches the push only at the next episode end unless ``apply``."""

    def __init__(self, num_envs: int, target_steps: int, inc_rate: float = 0.1, dec_rate: float = 0.2,
                 min_scale: float = 0.05, drop_gamma: float = 1.0):  # fmt: skip
        self.num_envs, self.target_steps = num_envs, target_steps
        self.inc_rate, self.dec_rate, self.min_scale, self.drop_gamma = inc_rate, dec_rate, min_scale, drop_gamma
        self.level = self.scale = float(min_scale)

    def update(self, episode_steps, terminated) -> dict[str, float]:
        """episode_steps: control steps of each episode that ends now; terminated: whether it ended by a true
        termination (cage drop, non-finite state), not by a time-out."""
        steps = np.asarray(episode_steps, dtype=np.float64).reshape(-1)
        term = np.asarray(terminated, dtype=bool).reshape(-1)
        if steps.size == 0:
            self.scale = self.level
            return {"value": self.level}
        target = float(max(int(self.target_steps), 1))
        progress = np.clip(steps / target, 0.0, 1.0)
        reached = steps >= target
        early = term & ~reached
        inc = reached * self.inc_rate
        pen = early * np.power(1.0 - progress, self.drop_gamma) * self.dec_rate
        delta = float((inc - pen).sum() / self.num_envs)
        self.level = float(min(max(self.level + delta, self.min_scale), 1.0))
        self.scale = self.level
        return {"value": self.level, "mean_episode_steps": float(steps.mean()), "mean_progress": float(progress.mean()),
                "reached_target_frac": float(reached.mean()), "early_drop_frac": float(early.mean()),
                "target_steps": target, "delta": delta}  # fmt: skip

    def set_level(self, value: float, apply: bool = True) -> None:
        self.level = float(value)
        if apply:
            self.scale = self.level

    def state(self) -> dict[str, float]:
        return {"level": self.level, "scale": self.scale}


class ReorientCurriculum:
    """Both curricula, updated in upstream's order at each episode end (before the reset events)."""

    def __init__(self, cfg: ReorientEventsCfg, num_envs: int):
        self.success = SuccessCurriculum(num_envs, cfg.count_threshold, cfg.delta_per_loop)
        self.adaptive = AdaptiveEpisodeCurriculum(num_envs, cfg.episode_target_steps, cfg.inc_rate, cfg.dec_rate,
                                                  cfg.min_scale, cfg.drop_gamma)  # fmt: skip

    def update(self, goal_reach_count, episode_steps, terminated) -> dict[str, dict[str, float]]:
        """The ended episodes' goals reached, lengths in control steps and true-termination flags."""
        return {"success_curriculum": self.success.update(goal_reach_count),
                "adaptive_episode": self.adaptive.update(episode_steps, terminated)}  # fmt: skip

    def levels(self) -> dict[str, float]:
        return {"success": self.success.level, "adaptive": self.adaptive.level, "adaptive_scale": self.adaptive.scale}

    def set_levels(self, success: float | None = None, adaptive: float | None = None, apply: bool = True) -> None:
        if success is not None:
            self.success.set_level(success)
        if adaptive is not None:
            self.adaptive.set_level(adaptive, apply)

    def state(self) -> dict[str, float]:
        return {"success": self.success.level, "adaptive": self.adaptive.level, "adaptive_scale": self.adaptive.scale}

    def load_state(self, state: dict[str, float]) -> None:
        self.success.level = float(state["success"])
        self.adaptive.level = float(state["adaptive"])
        self.adaptive.scale = float(state.get("adaptive_scale", state["adaptive"]))


# ------------------------------------------------------------------ the events
class ReorientEvents:
    """Startup randomization, resets, the interval push and the curricula of the reorient task for one batch.

    ``model``: the scene of ``task`` (supermimic_mlx.dex.scene.build_model(task)); ``batch``: its mujoco.batch.Batch
    with ``num_envs`` simulations; ``rng``: a NumPy Generator; ``randomize=False``: upstream's play mode."""

    def __init__(self, model: mujoco.MjModel, batch, num_envs: int, rng: np.random.Generator,
                 cfg: ReorientEventsCfg | None = None, randomize: bool = True, task: str = "hand2-reorient"):  # fmt: skip
        if batch.nsim != num_envs:
            raise ValueError(f"batch has {batch.nsim} simulations, not {num_envs}")
        self.model, self.batch, self.N, self.rng = model, batch, num_envs, rng
        self.cfg = cfg if cfg is not None else ReorientEventsCfg()
        self.randomize = randomize
        self.ix = ix = _Index(model, task)
        setup = SETUPS[task]
        self.pivot_in_root = setup.pivot_in_root
        self.default = {k: np.array(getattr(model, k)) for k in (
            "geom_friction", "geom_size", "geom_rbound", "geom_aabb", "geom_solref", "geom_solimp", "body_ipos",
            "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "dof_armature", "dof_damping")}  # fmt: skip
        # default states (mjlab InitialStateCfg: the scene's init_state keyframe and root poses)
        key = model.key("init_state")
        self.default_joint_pos = np.array(key.qpos[ix.joint_qadr])
        lo, hi = model.jnt_range[ix.joints, 0], model.jnt_range[ix.joints, 1]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * self.cfg.soft_joint_pos_limit_factor
        self.soft_lo, self.soft_hi = mid - half, mid + half
        self.root_pos = np.asarray(setup.root_pos, dtype=np.float64)
        self.root_quat = np.asarray(setup.root_rot, dtype=np.float64)
        self.cube_pos = np.asarray(setup.cube_pos, dtype=np.float64)
        J = len(ix.joints)
        offs = np.zeros((J, 2))
        for pat, rng_ in self.cfg.joint_reset_ranges:  # every matching pattern overwrites, as upstream's loop does
            hit = [i for i, n in enumerate(ix.joint_names) if re.fullmatch(pat, n)]
            offs[hit] = rng_
        self.joint_offset_range = offs
        # state views
        b = batch
        self.qpos, self.qvel = b.bind("qpos"), b.bind("qvel")
        self.mocap_pos, self.mocap_quat = b.bind("mocap_pos"), b.bind("mocap_quat")
        if randomize and self.cfg.stale_push_velocity:  # derived fields of the last substep (bound before any call)
            self._cvel, self._xpos, self._subtree_com = b.bind("cvel"), b.bind("xpos"), b.bind("subtree_com")
        # runtime state (ReorientRuntimeState) and interval timers (EventManager._interval_term_time_left)
        N = num_envs
        self.pert_dir = np.zeros((N, 3))
        self.pert_vel = np.zeros((N, 6))
        self.prev_joint_vel = np.zeros((N, J))  # reset_joint_acc_cache; only joint_acc_penalty reads it (inactive)
        self.time_left = rng.uniform(*self.cfg.interval_range_s, N)
        self.curriculum = ReorientCurriculum(self.cfg, N)
        # startup draws: identity until startup()
        nb, na = len(ix.robot_bodies), len(ix.actuators)
        self.com_offset = np.zeros((N, 3))
        self.friction_scale = np.ones((N, len(ix.friction_geoms)))
        self.geom_size_scale = np.ones(N)
        self.pad_contact_scale = np.ones((N, 4))  # timeconst, dampratio, width, dmin
        self.finger_contact_scale = np.ones((N, 4))
        self.object_size_scale = np.ones(N)
        self.object_mass_scale = np.ones(N)
        self.kp_scale, self.kd_scale = np.ones((N, na)), np.ones((N, na))
        self.armature_scale = np.ones((N, J))
        self._encoder_bias = np.zeros((N, J))
        self.link_inertia_scale = np.ones((N, nb, 3))
        self.link_mass_scale = np.ones((N, nb))

    # ---------------------------------------------------------------- startup
    def startup(self) -> None:
        """Every startup event once per world, in upstream's order, from the compiled defaults (scale / add use
        mjlab's defaults, so nothing compounds), then mj_setConst per world (upstream: one recompute at the strongest
        level fired, set_const, for body_mass / body_ipos / inertia / armature)."""
        if not self.randomize:
            return
        c, ix, d, N, b = self.cfg, self.ix, self.default, self.N, self.batch
        u = lambda r, shape: self.rng.uniform(r[0], r[1], shape)  # noqa: E731
        # object_com (dr.body_com_offset: add, per axis)
        self.com_offset = u(c.object_com_range, (N, 3))
        b.expand("body_ipos")[:, ix.cube_body] = d["body_ipos"][ix.cube_body] + self.com_offset
        # The cube compiles as a "simple" body (inertial frame = body frame): CPU MuJoCo would ignore the offset in its
        # kinematics (xipos = xpos) and mj_setConst rejects it. Cleared flags let mj_setConst recompute body_sameframe
        # per world, so xipos carries the offset as in MuJoCo Warp, whose kinematics has no such shortcut. The mass
        # matrix keeps the compiled diagonal-only layout of the cube's free joint in both engines, so the
        # translation-rotation coupling of the offset is dropped (gravity at the COM spins a free cube): measured on
        # mujoco-warp 3.11 (Dex-Supermimic's), this reproduces upstream's cube to 0.003 rad/s where exact physics differs
        # by 2.3 rad/s after 50 ms of free spin. A scene compiled with spec.body("object/cube").simple = 0 gets exact
        # physics from the same code (tests/test_dex_events.py checks both).
        b.expand("body_simple")[:, ix.cube_body] = 0
        b.expand("dof_simplenum")[:, ix.cube_dofadr : ix.cube_dofadr + 6] = 0
        # robot_friction (dr.geom_friction: scale, axis 0, an independent draw per geom)
        self.friction_scale = u(c.robot_friction_range, (N, len(ix.friction_geoms)))
        fr = b.expand("geom_friction")
        fr[:, ix.friction_geoms, 0] = d["geom_friction"][ix.friction_geoms, 0] * self.friction_scale
        # robot_geom_size (randomize_geom_size_uniform: one scale per world, all size entries, bounds recomputed)
        self.geom_size_scale = u(c.robot_geom_size_range, N)
        self._scale_geoms(ix.size_geoms, self.geom_size_scale)
        # contact_params_palm_thumb, contact_params_fingers (randomize_contact_params: one scale per world each)
        self.pad_contact_scale = self._contact_params(ix.pad_geoms, (c.pad_timeconst_range, c.pad_dampratio_range,
                                                                     c.pad_width_range, c.pad_dmin_range))  # fmt: skip
        self.finger_contact_scale = self._contact_params(ix.finger_param_geoms, (c.finger_timeconst_range,
                                                         c.finger_dampratio_range, c.finger_width_range, c.finger_dmin_range))  # fmt: skip
        # object_size (randomize_geom_size_uniform on the cube; mass and inertia untouched, as upstream)
        self.object_size_scale = u(c.object_size_range, N)
        self._scale_geoms(np.array([ix.cube_geom]), self.object_size_scale)
        # object_mass (randomize_body_mass_and_inertia: one scale for mass and inertia)
        self.object_mass_scale = u(c.object_mass_range, N)
        mass, inertia = b.expand("body_mass"), b.expand("body_inertia")
        mass[:, ix.cube_body] = d["body_mass"][ix.cube_body] * self.object_mass_scale
        inertia[:, ix.cube_body] = d["body_inertia"][ix.cube_body] * self.object_mass_scale[:, None]
        # pd_gains (dr.pd_gains, position actuators: log-uniform scales of kp = gainprm[0] = -biasprm[1], kd = -biasprm[2])
        na = len(ix.actuators)
        self.kp_scale = np.exp(u(np.log(c.kp_range), (N, na)))
        self.kd_scale = np.exp(u(np.log(c.kd_range), (N, na)))
        gp, bp = b.expand("actuator_gainprm"), b.expand("actuator_biasprm")
        gp[:, ix.actuators, 0] = d["actuator_gainprm"][ix.actuators, 0] * self.kp_scale
        bp[:, ix.actuators, 1] = d["actuator_biasprm"][ix.actuators, 1] * self.kp_scale
        bp[:, ix.actuators, 2] = d["actuator_biasprm"][ix.actuators, 2] * self.kd_scale
        # robot_dof_armature (dr.joint_armature: scale per dof)
        self.armature_scale = u(c.armature_range, (N, len(ix.joints)))
        b.expand("dof_armature")[:, ix.joint_dofadr] = d["dof_armature"][ix.joint_dofadr] * self.armature_scale
        # encoder_bias (dr.encoder_bias: per joint; read by the controller and the observations)
        self._encoder_bias = u(c.encoder_bias_range, (N, len(ix.joints)))
        # robot_link_inertia (randomize_body_inertia: an independent scale per body and principal axis)
        self.link_inertia_scale = u(c.link_inertia_range, (N, len(ix.robot_bodies), 3))
        inertia[:, ix.robot_bodies] = d["body_inertia"][ix.robot_bodies] * self.link_inertia_scale
        # robot_link_mass (dr.body_mass: scale per body; inertia stays as drawn above)
        self.link_mass_scale = u(c.link_mass_range, (N, len(ix.robot_bodies)))
        mass[:, ix.robot_bodies] = d["body_mass"][ix.robot_bodies] * self.link_mass_scale
        b.set_const()

    def _scale_geoms(self, ids: np.ndarray, scale: np.ndarray) -> None:
        """geom_size = default * scale for primitive geoms, with geom_rbound / geom_aabb (the bounds MuJoCo's
        broadphase and narrowphase read) recomputed. The AABB center of a primitive is 0 and stays."""
        b = self.batch
        size = b.expand("geom_size")
        size[:, ids] = self.default["geom_size"][ids] * scale[:, None, None]
        rb, half = geom_bounds(self.model.geom_type[ids], size[:, ids])
        b.expand("geom_rbound")[:, ids] = rb
        b.expand("geom_aabb")[:, ids, 3:6] = half

    def _contact_params(self, ids: np.ndarray, ranges) -> np.ndarray:
        """solref[0] (time constant), solref[1] (damping ratio), solimp[2] (width), solimp[0] (dmin) scaled from the
        defaults, one scale of each per world for all the geoms."""
        b, d = self.batch, self.default
        s = np.stack([self.rng.uniform(lo, hi, self.N) for lo, hi in ranges], -1)
        solref, solimp = b.expand("geom_solref"), b.expand("geom_solimp")
        solref[:, ids, 0] = d["geom_solref"][ids, 0] * s[:, 0:1]
        solref[:, ids, 1] = d["geom_solref"][ids, 1] * s[:, 1:2]
        solimp[:, ids, 2] = d["geom_solimp"][ids, 2] * s[:, 2:3]
        solimp[:, ids, 0] = d["geom_solimp"][ids, 0] * s[:, 3:4]
        return s

    # ---------------------------------------------------------------- the simulator context
    def _field(self, name: str) -> np.ndarray:
        v = self.batch.expanded(name)
        if v is not None:
            return v
        m = getattr(self.model, name)
        return np.broadcast_to(m, (self.N,) + m.shape)

    def summary_ratios(self) -> np.ndarray:
        """(N, 6) float32, dr_params_privileged: friction (mean over the friction geoms), object mass, Kp, Kd (means
        over the actuators), joint damping (0: Hand 2 has none and upstream divides by max(0, 1e-8)), object size."""
        ix, d = self.ix, self.default
        fr = self._field("geom_friction")[:, ix.friction_geoms, 0] / np.maximum(d["geom_friction"][ix.friction_geoms, 0], 1e-8)
        ms = self._field("body_mass")[:, [ix.cube_body]] / np.maximum(d["body_mass"][[ix.cube_body]], 1e-8)
        kp, kd = self._gain_ratios()
        dmp = self._field("dof_damping")[:, ix.joint_dofadr] / np.maximum(d["dof_damping"][ix.joint_dofadr], 1e-8)
        sz = self._field("geom_size")[:, ix.cube_geom] / np.maximum(d["geom_size"][ix.cube_geom], 1e-8)
        cols = (fr.mean(-1), ms.mean(-1), kp.mean(-1), kd.mean(-1), dmp.mean(-1), sz.mean(-1))
        return np.stack(cols, -1).astype(np.float32)

    def _gain_ratios(self) -> tuple[np.ndarray, np.ndarray]:
        a, d = self.ix.actuators, self.default
        kp = self._field("actuator_gainprm")[:, a, 0] / np.maximum(d["actuator_gainprm"][a, 0], 1e-8)
        kd = self._field("actuator_biasprm")[:, a, 2] / np.minimum(d["actuator_biasprm"][a, 2], -1e-8)  # -kd: keep the sign
        return kp, kd

    def gain_ratios(self) -> np.ndarray:
        """(N, 40) float32: the 20 Kp ratios, then the 20 Kd ratios, in actuator order (Dex-Supermimic's
        actuator_kp_ratios / actuator_kd_ratios)."""
        return np.concatenate(self._gain_ratios(), -1).astype(np.float32)

    def context(self) -> np.ndarray:
        """(N, 46) float32: Dex-Supermimic's simulator context, summary_ratios() then gain_ratios()."""
        return np.concatenate((self.summary_ratios(), self.gain_ratios()), -1)

    def release_context(self) -> np.ndarray:
        """(N, 106) float32: the simulator context the released checkpoints were trained with (Dex-Supermimic's first
        commit): the raw friction (sliding, torsional, rolling) of every active collision geom of the hand, then of the
        cube (22 x 3), then gain_ratios(). Friction is drawn per geom, so this keeps what the summary's mean loses."""
        fr = self._field("geom_friction")[:, self.ix.collision_geoms, :].reshape(self.N, -1)
        return np.concatenate((fr, self.gain_ratios()), -1).astype(np.float32)

    def encoder_bias(self) -> np.ndarray:
        """(N, 20): per-joint encoder offsets (zero without randomization)."""
        return self._encoder_bias

    # ---------------------------------------------------------------- reset
    def reset(self, ids) -> dict[str, np.ndarray]:
        """Reset events for worlds ``ids`` (sorted unique ints or a boolean mask), as mjlab's _reset_idx runs them:
        MuJoCo reset to the model defaults (clears velocities, controls and the solver warm start), then

        - reset_robot_pose: the mocap root pitched by U(-0.4, 0.1) rad: Hand 2 (reset_root_pose_about_world_axes) about
          the world Y axis through the mount pivot (palm frame ``pivot_in_root``), Hand 1 (reset_root_state_uniform)
          about the root's own Y axis;
        - reset_robot_joints (reset_joints_within_limits_range, abs, default offset): default pose + U(range) per
          joint, clipped to the soft limits; zero joint velocity;
        - reset_object_pose (reset_object_orientation): uniform random cube orientation, init position + U(-1, 1) *
          0.01 per axis, zero velocity (the cube is not moved with the hand's pitch, as upstream);
        - reset_object_disturbance_force, reset_joint_acc_cache: caches cleared;
        - the interval timers of these worlds resampled (EventManager.reset).

        Returns ids, joint_pos (n, 20), palm_pos (n, 3), palm_quat (n, 4) (the mocap / palm root pose), cube_pos,
        cube_quat, pitch."""
        ids = np.asarray(ids)
        ids = np.flatnonzero(ids) if ids.dtype == bool else np.unique(ids.astype(np.int64))
        n, c, ix, rng = len(ids), self.cfg, self.ix, self.rng
        if n == 0:
            e = np.zeros((0,))
            return dict(ids=ids, joint_pos=np.zeros((0, len(ix.joints))), palm_pos=np.zeros((0, 3)), palm_quat=np.zeros((0, 4)),
                        cube_pos=np.zeros((0, 3)), cube_quat=np.zeros((0, 4)), pitch=e)  # fmt: skip
        self.batch.reset(ids, stage=mujoco.mjtStage.mjSTAGE_NONE)
        # robot root: the pitch about world Y through the pivot (Hand 2), or about the root's own Y axis (Hand 1)
        pitch = rng.uniform(*c.robot_pitch_range, n)
        delta = np.zeros((n, 4))
        delta[:, 0], delta[:, 2] = np.cos(pitch / 2), np.sin(pitch / 2)  # quat_from_euler_xyz(0, pitch, 0)
        root_pos, root_quat = np.broadcast_to(self.root_pos, (n, 3)), np.broadcast_to(self.root_quat, (n, 4))
        if self.pivot_in_root is None:
            palm_pos, palm_quat = root_pos.copy(), quat_mul(root_quat, delta)
        else:
            center = root_pos + quat_apply(root_quat, np.broadcast_to(np.asarray(self.pivot_in_root, dtype=np.float64), (n, 3)))
            palm_pos = center + quat_apply(delta, root_pos - center)
            palm_quat = quat_mul(delta, root_quat)
        self.mocap_pos[ids, ix.mocap_id] = palm_pos
        self.mocap_quat[ids, ix.mocap_id] = palm_quat
        # joints
        lo, hi = self.joint_offset_range[:, 0], self.joint_offset_range[:, 1]
        q = lo + rng.random((n, len(ix.joints))) * (hi - lo) + self.default_joint_pos
        q = np.clip(q, self.soft_lo, self.soft_hi)
        self.qpos[ids[:, None], ix.joint_qadr[None, :]] = q
        self.qvel[ids[:, None], ix.joint_dofadr[None, :]] = 0.0
        # cube
        cube_quat = random_quat_uniform(rng, n)
        cube_pos = self.cube_pos + (rng.random((n, 3)) * 2.0 - 1.0) * c.cube_pos_noise
        cq, cv = ix.cube_qadr, ix.cube_dofadr
        self.qpos[ids, cq : cq + 3] = cube_pos
        self.qpos[ids, cq + 3 : cq + 7] = cube_quat
        self.qvel[ids, cv : cv + 6] = 0.0
        # caches and interval timers
        self.pert_dir[ids] = 0.0
        self.pert_vel[ids] = 0.0
        self.prev_joint_vel[ids] = 0.0
        self.time_left[ids] = rng.uniform(*c.interval_range_s, n)
        return dict(ids=ids, joint_pos=q, palm_pos=palm_pos, palm_quat=palm_quat, cube_pos=cube_pos, cube_quat=cube_quat,
                    pitch=pitch)  # fmt: skip

    # ---------------------------------------------------------------- interval push
    def linear_progress(self, step_counter: int) -> float:
        """get_linear_progress: 0 up to warmup_frac of max_common_steps, 1 from rampup_frac, linear between."""
        if self.cfg.max_common_steps is None:
            raise ValueError("set ReorientEventsCfg.max_common_steps (the trainer's total control steps) for the time ramp")
        total = max(float(self.cfg.max_common_steps), 1.0)
        warm, ramp = self.cfg.warmup_frac * total, self.cfg.rampup_frac * total
        step = float(step_counter)
        if step <= warm:
            return 0.0
        if step >= ramp:
            return 1.0
        return float((step - warm) / max(ramp - warm, 1.0))

    def current_max_speed(self, step_counter: int, adaptive_scale: float | None = None) -> float:
        c = self.cfg
        lp = self.linear_progress(step_counter) if c.use_time_ramp else 1.0
        scale = self.curriculum.adaptive.scale if adaptive_scale is None else adaptive_scale
        return c.min_speed + (c.max_speed - c.min_speed) * lp * scale

    def disturbance(self, step_counter: int, episode_len, adaptive_scale: float | None = None) -> dict[str, np.ndarray]:
        """The interval event object_disturbance_force (apply_velocity_disturbance), once per control step after the
        physics substeps and before the resets of that step, as mjlab's step() runs interval events.

        Each world's timer drops by step_dt; a world fires when it is below 1e-6 and draws a new interval
        U(0.6, 1.8) s. A firing world's caches are cleared; if its episode time (episode_len * step_dt) is at least
        warmup_time_s it is pushed: direction uniform on the sphere, speed U(min_speed, max(min_speed, v_max)),
        v_max = min_speed + (max_speed - min_speed) * linear_progress(step_counter) * adaptive scale, added to the cube's
        world linear velocity; pert_dir = direction, pert_vel = (velocity, 0, 0, 0).

        Upstream reads the cube velocity from derived quantities (cvel, xpos, subtree_com), which after mj_step lag
        the state by one substep, and writes it back plus the push: the cube's velocity becomes the one at the start of
        the last substep plus the push. That is reproduced from the batch's derived fields, which have the same lag
        after ``batch.step(stage=mjSTAGE_NONE)``; a forward() in between makes them current (the push then adds to
        the current velocity), and ``stale_push_velocity=False`` always adds to the current velocity.

        episode_len: (N,) control steps since each world's reset, counting this one (mjlab's episode_length_buf after
        its increment). adaptive_scale: default the adaptive curriculum's ``scale``.

        Returns fired (N,) and active (N,) masks, velocity (N, 3) (the sampled world-frame push), dlin_w and
        dang_w (N, 3): the change of the cube's world linear velocity (at the body origin) and angular velocity."""
        N, c, ix = self.N, self.cfg, self.ix
        out = dict(fired=np.zeros(N, bool), active=np.zeros(N, bool), velocity=np.zeros((N, 3)), dlin_w=np.zeros((N, 3)),
                   dang_w=np.zeros((N, 3)))  # fmt: skip
        if not self.randomize:
            return out
        self.time_left -= c.step_dt
        fired = np.flatnonzero(self.time_left < 1e-6)
        if len(fired) == 0:
            return out
        self.time_left[fired] = self.rng.uniform(*c.interval_range_s, len(fired))
        out["fired"][fired] = True
        v_max = self.current_max_speed(step_counter, adaptive_scale)
        t = np.asarray(episode_len, dtype=np.float64)[fired] * c.step_dt
        act = fired[t >= c.warmup_time_s]
        self.pert_dir[fired] = 0.0
        self.pert_vel[fired] = 0.0
        if len(act) == 0:
            return out
        n = len(act)
        direction = self.rng.standard_normal((n, 3))
        direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-6)
        speed = self.rng.uniform(c.min_speed, max(c.min_speed, v_max), (n, 1))
        velocity = direction * speed
        self.pert_dir[act] = direction
        self.pert_vel[act, :3] = velocity
        cq, cv, body = ix.cube_qadr, ix.cube_dofadr, ix.cube_body
        R = nprot.quat_to_mat(self.qpos[act, cq + 3 : cq + 7])
        qv = self.qvel[act, cv : cv + 6]
        lin_now, ang_now_w = qv[:, :3], np.einsum("nij,nj->ni", R, qv[:, 3:])
        if c.stale_push_velocity:  # mjlab root_link_vel_w: compute_velocity_from_cvel(xpos, subtree_com, cvel)
            cvel = self._cvel[act, body]
            lin_ref = cvel[:, 3:] - np.cross(cvel[:, :3], self._subtree_com[act, body] - self._xpos[act, body])
            ang_ref_w = cvel[:, :3]
        else:
            lin_ref, ang_ref_w = lin_now, ang_now_w
        lin_new = lin_ref + velocity
        self.qvel[act, cv : cv + 3] = lin_new
        self.qvel[act, cv + 3 : cv + 6] = np.einsum("nji,nj->ni", R, ang_ref_w)  # world -> body frame (current pose)
        out["active"][act] = True
        out["velocity"][act] = velocity
        out["dlin_w"][act] = lin_new - lin_now
        out["dang_w"][act] = ang_ref_w - ang_now_w
        return out


# ------------------------------------------------------------------ benchmark: python -m supermimic_mlx.dex.events
def _benchmark(sizes=(1024, 2048), control_hz: int = 50, steps: int = 200) -> None:
    import os

    from mujoco.batch import Batch

    from .scene import build_model

    m = build_model("hand2-reorient")
    nthread = int(os.environ.get("SIM_THREADS", os.cpu_count() or 8))
    for N in sizes:
        b = Batch(m, N, nthread=min(nthread, max(1, N // 8)))
        rng = np.random.default_rng(0)
        cfg = ReorientEventsCfg(control_hz=control_hz, max_common_steps=20064)
        ev = ReorientEvents(m, b, N, rng, cfg)
        t0 = time.perf_counter()
        ev.startup()
        t_startup = time.perf_counter() - t0
        ev.reset(np.arange(N))
        b.forward()
        ctrl = b.bind("ctrl")
        ctrl[:] = ev.default_joint_pos
        ep = np.full(N, 1000)  # past the push warm-up
        t_dist, t_reset, t_phys, nfire = [], [], [], 0
        for k in range(steps):
            t0 = time.perf_counter()
            b.step(nstep=cfg.decimation)
            t_phys.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            out = ev.disturbance(15000, ep)
            t_dist.append(time.perf_counter() - t0)
            nfire += int(out["fired"].sum())
            if k % 20 == 0:
                ids = np.sort(rng.choice(N, N // 10, replace=False))
                t0 = time.perf_counter()
                ev.reset(ids)
                t_reset.append(time.perf_counter() - t0)
        ms = lambda x: 1e3 * float(np.median(x))  # noqa: E731
        print(f"N={N}: startup {1e3 * t_startup:.1f} ms | reset of {N // 10} worlds {ms(t_reset):.3f} ms | "
              f"disturbance {ms(t_dist):.3f} ms per control step ({nfire / steps:.1f} pushes per step) | "
              f"physics {ms(t_phys):.2f} ms per control step ({cfg.decimation} substeps)")  # fmt: skip


if __name__ == "__main__":
    _benchmark()
