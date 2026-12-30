# SPDX-License-Identifier: Apache-2.0
"""DexGO's batched environment (arXiv 2611.36195, implemented from the paper's description): the scene of
dex.dexgo.scene in N worlds of mujoco.batch, reset into given grasps, driven by DexGO's incremental action, with the
domain randomization of the paper's Table S1.

Action (N, 26), clipped to [-1, 1]: [a_p (3), a_r (3), a_q (20)]. Each control step re-anchors the wrist target (the
mocap body the wrist is welded to) on the measured wrist pose p, R (quaternion q), in the env's action_frame:
    "world" (the default; the grasp tool's): p_target = p + 0.03 a_p (m), R_target = exp([0.06 a_r]x) R, increments
        in the world frame (target quaternion rotvec_quat(0.06 a_r) (x) q);
    "wrist" (training: the policy observes everything in the wrist frame, where a world-frame increment, which needs
        the wrist's yaw, could not be computed): p_target = p + R (0.03 a_p), R_target = R exp([0.06 a_r]x),
        increments in the wrist's own frame (target quaternion q (x) rotvec_quat(0.06 a_r)).
Both compose as quaternions, so the target never jumps where a rotation vector would wrap at pi. The finger commands
(position-actuator targets) integrate cmd = clip(cmd + 0.0417 a_q, lo, hi) within the joint ranges, so a command at
its limit does not wind up. Then 6 physics steps of 1/120 s.

Wrist tracking (wrist_track, WRIST_TRACKS; ruling P3-m): how the wrist follows that target within the 50 ms control
step. The target is the same under all of them, anchored on the measured pose (the paper's increments "applied to the
measured wrist pose"); the numbers are a free hand's full 3 cm step from rest (docs/dexgo_hillclimb.md, "Wrist
tracking"):
    "snap" (the default here; the earlier behaviour, bit for bit): the target set once, the stiff weld
        (scene.WRIST_WELD_SOLREF) closes 45 % of the gap in the first 8 ms physics step: ~195 m/s^2 peak (~335 at
        a_p = (1, 1, 1)), 98 % at the step's end;
    "ramp": the target moves linearly (its rotation by slerp, the shorter way) from the previous target (the mocap's
        pose: the last step's target, or the reset pose) to the new one over the 6 physics steps, the new one in force
        in the last; the stiff weld trails the moving target by ~1.25 physics steps: ~38 m/s^2 peak, 80 % at the step's
        end, 83 % per step under a constant full action;
    "ramp2" .. "ramp5" (ruling P3-n): the same ramp over the first k = 2 .. 5 physics steps, the new target then held
        for the rest of the control step, so the wrist lands within the step ("ramp" is k = 6): ramp2 / 3 / 4 peak at
        ~98 / 66 / 49 m/s^2 and reach 96 / 94 / 91 % at the step's end (the DexGO preset's is ramp2);
    "soft": the target set once, the wrist weld's solref WRIST_SOFT_SOLREF instead of the scene's (a PD wrist that
        tracks over the control period): ~53 m/s^2 peak, 90 % at the step's end without overshooting the position, 95 %
        per step under a constant full action.
Under the ramps and soft the wrist can still be moving when the next step starts: its target is anchored on where the
wrist is measured then, not on the previous target, so a zero action stops it near there (it settles at most ~10 % of
a full step beyond).

Translation step (wrist_pos_step, ruling P3-p): the 0.03 above is the default and the paper's; it is configurable per
environment (0 < step <= 0.05 m). The DexGO preset halves it to 0.015: drops are 80 % of the trained policy's failures
and a halved translation output halves them on two trained policies (18.3 -> 7.3 %, 16.1 -> 8.1 %), a recorded
deviation from the paper. The rotation and finger steps are unchanged.

Randomization (randomize=True), redrawn for a world at each of its resets: object mass U(0.15, 0.30) kg (inertia scaled
with it), friction U(0.5, 1.0) (the object geom's: it has the contact priority, so hand-object and floor-object
contacts take it), centre of mass on the long axis at U(0.25, 0.75) of the length, finger PD stiffness U(5.8, 6.2)
N m/rad and damping U(0.127, 0.156) N m s/rad (one draw per world for all 20 fingers). And every control step, with
probability 0.25 per world, a force pulse on the object: per axis N(0, (2 N/kg x the world's object mass)^2), applied
at the object's centre of mass (xfrc_applied) for that control step's 6 physics steps, then cleared. randomize=False:
the object's own ObjectParams mass, friction and CoM, the nominal gains 6.0 / 0.14, no pulses. Finger configuration
noise (+-0.02 rad) is an observation term (Phase 2): the state here is clean.

State (state(), and step()'s return), float64 except contact; all in the world frame:
    wrist_pos (3), wrist_quat (4, wxyz, normalized), wrist_vel (6: linear velocity of the wrist origin, then angular
    velocity), finger_q (20), finger_qd (20), finger_cmd (20: the position targets in force), object_pos (3: the object
    body's origin, its geometric centre), object_quat (4), object_vel (6: as wrist_vel), contact (26, bool: the sensor
    found a contact with the object), contact_force (26: |net force on the object| of the sensor's contacts, N),
    finger_tau (20: actuator forces, within +-2 N m), pulse (3: the force pulse that acted during the last step, N).
The 26 contact channels are scene.SENSOR_BODIES' (tip1..tip5, link{f}_{j} for f, j in 1..5 x 1..4, palm); the five
link{f}_1 channels are always zero, because Hand 2's collision overlay gives link 1 no collision geometry (the layout
keeps them). After step(), contacts, contact forces and finger torques are those MuJoCo computed in the control
step's last physics step (as mj_step reports them: at the state one physics step before the returned pose); after
reset() they are computed at the reset state.

Each world starts as the model's defaults (objects[0] on the floor, the open hand at the workspace centre, nominal
physics): reset it into a grasp before use. A reset puts the fingers at the grasp's finger_q and their commands at its
finger_cmd (the squeezing targets that held it in the grasp check: a settled grasp's joints sit short of them where
the fingers press on the object), else at finger_q.

Instability (unstable()): a world is flagged if its qpos or qvel is non-finite; its object or wrist origin is more than
3 m from the workspace centre; an axis of the object's linear velocity exceeds 80 m/s or a finger joint 80 rad/s (the
pen's thresholds); or MuJoCo reset it to the model's defaults after a bad (NaN or huge) value, which mj_step does
without raising. That reset shows in two ways, either of which flags the world until its next reset():
    its clock is more than 1e-9 s behind the expected time, the control steps since its reset() x 6 timesteps (summed
        as mj_step sums them, so the two agree bit for bit however long a world runs): MuJoCo restarted it at 0;
    MuJoCo's bad-value warning counters (BADQPOS, BADQVEL, BADQACC) are nonzero; reset() clears them.
Stepping env.batch directly (grasps.run_check does) puts the clock ahead of the expected time, which is not an
instability: only a clock behind it counts (ruling R2-3). The counters catch MuJoCo's reset however the world was
stepped, also in its first control step after a reset(), where the restarted clock shows the expected time again.
unstable_causes() gives each criterion apart (UNSTABLE_CAUSES: nonfinite, far, fast, clock, warning); a MuJoCo reset
usually shows as both clock and warning.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np
from mujoco.batch import Batch

from ... import nprot
from ..events import quat_mul
from . import scene as sc
from .objects import COM_RANGE, FRICTION_RANGE, MASS_RANGE, ObjectParams, com

NUM_ACTIONS = 26
WRIST_POS_STEP = 0.03  # m per control step at |a_p| = 1 (the default; the paper's)
MAX_WRIST_POS_STEP = 0.05  # the largest wrist_pos_step DexGoEnv accepts
WRIST_ROT_STEP = 0.06  # rad per control step at |a_r| = 1
FINGER_STEP = 0.0417  # rad per control step at |a_q| = 1
# how the wrist follows its target over a control step (module docstring); rampK: the ramp over the first K physics
# steps
WRIST_TRACKS = ("snap", "ramp", "ramp2", "ramp3", "ramp4", "ramp5", "soft")
# soft: the wrist weld's solref (time constant 40 ms, ~0.8 control periods; damping ratio 0.6): reference dynamics
# r'' = -(2 / 0.04) r' - r / (0.04 x 0.6)^2, natural frequency 42 rad/s. Measured, not the solref's nominal lag: from a
# grid of time constants 17-50 ms x ratios 0.5-1.0 (docs/dexgo_hillclimb.md, "Wrist tracking"), the softest that ends
# a full step from rest at ~90 % without overshooting the target's position (its rotation by at most 6 %); time
# constant 50 ms reaches only 32 % (ratio 1.0) or 74 % (0.6), and 50 ms at 0.5 overshoots by 10 %
WRIST_SOFT_SOLREF = (0.04, 0.6)
KP_RANGE = (5.8, 6.2)
KD_RANGE = (0.127, 0.156)
PULSE_PROB = 0.25
PULSE_STD_PER_KG = 2.0  # N/kg: per-axis standard deviation per kg of object mass
CONTEXT_FIELDS = ("mass", "friction", "com", "kp", "kd")  # com: CoM offset along the long axis from the centre, m
ACTION_FRAMES = ("world", "wrist")
UNSTABLE_DIST = 3.0  # m: the object or wrist origin from the workspace centre
UNSTABLE_VEL = 80.0  # m/s on an axis of the object's linear velocity, rad/s of a finger joint
CLOCK_TOL = 1e-9  # s: a clock this far behind the expected time was restarted by MuJoCo
# unstable_causes()' criteria: a non-finite qpos / qvel, beyond UNSTABLE_DIST, beyond UNSTABLE_VEL, a clock behind the
# expected time, MuJoCo's bad-value warnings
UNSTABLE_CAUSES = ("nonfinite", "far", "fast", "clock", "warning")
# MuJoCo's warnings for the bad values after which mj_step resets the world to the model's defaults
_RESET_WARNINGS = [int(w) for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                    mujoco.mjtWarning.mjWARN_BADQACC)]  # fmt: skip
NUM_CONTACTS = len(sc.SENSOR_BODIES)
NF = len(sc.FINGER_JOINTS)


def state_fields() -> dict[str, tuple[tuple[int, ...], type]]:
    """{state key: (per-world shape, dtype)} of state() and step()."""
    f, nf, nc = np.float64, NF, NUM_CONTACTS
    return {"wrist_pos": ((3,), f), "wrist_quat": ((4,), f), "wrist_vel": ((6,), f), "finger_q": ((nf,), f),
            "finger_qd": ((nf,), f), "finger_cmd": ((nf,), f), "object_pos": ((3,), f), "object_quat": ((4,), f),
            "object_vel": ((6,), f), "contact": ((nc,), np.bool_), "contact_force": ((nc,), f),
            "finger_tau": ((nf,), f), "pulse": ((3,), f)}  # fmt: skip


def rotvec_quat(v: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz unit quaternions of rotation vectors v (..., 3): exp, with w = cos(|v| / 2) >= 0 for |v| <= pi."""
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.concatenate((np.cos(0.5 * theta), v * (0.5 * np.sinc(theta / (2.0 * np.pi)))), -1)


def quat_rotvec(q: np.ndarray) -> np.ndarray:
    """(..., 3) rotation vectors of unit wxyz quaternions q (..., 4), the shorter way round (|v| <= pi): rotvec_quat's
    inverse up to the quaternion's sign."""
    q = np.where(q[..., :1] < 0.0, -q, q)
    s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, q[..., :1])
    # angle / s -> 2 / w as s -> 0
    scale = np.divide(angle, s, out=2.0 / np.maximum(q[..., :1], 1e-300), where=s > 1e-12)
    return q[..., 1:] * scale


def ramp_steps(wrist_track: str) -> int | None:
    """The physics steps a wrist_track's ramp takes (of scene.DECIMATION; the target then holds): "ramp" all of them,
    "rampK" K; None for the trackings that set the target once (snap, soft)."""
    if wrist_track not in WRIST_TRACKS:
        raise ValueError(f"wrist_track must be one of {WRIST_TRACKS}, got {wrist_track!r}")
    if wrist_track == "ramp":
        return sc.DECIMATION
    return int(wrist_track[4:]) if wrist_track.startswith("ramp") else None


def _unit(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _world_vel(R: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """(N, 6) world-frame (linear, angular) velocity of free joints of orientation R (N, 3, 3): qvel holds the linear
    velocity in the world frame and the angular velocity in the body frame."""
    return np.concatenate((qd[:, :3], np.einsum("nij,nj->ni", R, qd[:, 3:])), -1)


class DexGoEnv:
    """N worlds of the DexGO scene: grasp resets, the incremental wrist and finger action, Table S1 randomization."""

    def __init__(self, num_envs: int, objects: list[ObjectParams], seed: int, nthread: int | None = None,
                 randomize: bool = True, action_frame: str = "world", noslip_iterations: int | None = None,
                 cone: str | None = None, wrist_track: str = "snap",
                 wrist_pos_step: float = WRIST_POS_STEP, substeps: int = 1):  # fmt: skip
        """objects: the objects worlds may hold (reset's object_ids index this list); nthread: simulation threads
        (default SIM_THREADS or the CPU count), at most one per 8 worlds; action_frame: "world" or "wrist", the frame
        of the wrist action's increments (see the module docstring); noslip_iterations, cone: the model's (None: the
        scene's NOSLIP_ITERATIONS, CONE; the grasp check runs with grasps.CHECK_NOSLIP_ITERATIONS, CHECK_CONE);
        wrist_track: WRIST_TRACKS, how the wrist follows its target within a control step (the module docstring);
        wrist_pos_step: the wrist's translation per control step at |a_p| = 1, in m, 0 < step <= 0.05 (ruling P3-p);
        substeps: each physics step split into this many (an integer >= 1; 1, the scene's): timestep TIMESTEP / substeps,
        DECIMATION x substeps physics steps per control step and a rampK ramp over K x substeps of them, so the ramp,
        the control step and every solref (the wrist weld's 2 x TIMESTEP included) keep their lengths in seconds; an
        evaluation-time A/B of MuJoCo's step size (docs/dexgo_hillclimb.md, 2026-12-30)."""
        if action_frame not in ACTION_FRAMES:
            raise ValueError(f"action_frame must be one of {ACTION_FRAMES}, got {action_frame!r}")
        self._ramp_steps = ramp_steps(wrist_track)  # ValueError for an unknown tracking
        if not 0.0 < wrist_pos_step <= MAX_WRIST_POS_STEP:  # also False for nan
            raise ValueError(f"wrist_pos_step must be in (0, {MAX_WRIST_POS_STEP}] m, got {wrist_pos_step!r}")
        self.wrist_pos_step = wrist_pos_step
        if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
            raise ValueError(f"substeps must be an integer >= 1, got {substeps!r}")
        self.substeps = int(substeps)
        if self._ramp_steps is not None:
            self._ramp_steps *= self.substeps
        self.N, self.objects, self.randomize, self.action_frame = num_envs, list(objects), randomize, action_frame
        self.wrist_track = wrist_track
        self.rng = np.random.default_rng(seed)
        self.model, self.index = m, ix = sc.build_model(self.objects, noslip_iterations, cone)
        if wrist_track == "soft":  # the wrist weld only (object_hold keeps the stiff one)
            m.eq_solref[ix.wrist_eq] = WRIST_SOFT_SOLREF
        if self.substeps > 1:
            m.opt.timestep = sc.TIMESTEP / self.substeps
        self.decimation = sc.DECIMATION * self.substeps
        nthread = nthread if nthread is not None else int(os.environ.get("SIM_THREADS", os.cpu_count() or 8))
        self.batch = b = Batch(m, num_envs, nthread=min(nthread, max(1, num_envs // 8)))
        self.qpos, self.qvel, self.ctrl = b.bind("qpos"), b.bind("qvel"), b.bind("ctrl")
        self.mocap_pos, self.mocap_quat, self.xfrc = b.bind("mocap_pos"), b.bind("mocap_quat"), b.bind("xfrc_applied")
        self.sensordata, self.actuator_force = b.bind("sensordata"), b.bind("actuator_force")
        self.time, self._dt = b.bind("time"), m.opt.timestep
        # sensordata columns of the 26 sensors' (found, fx, fy, fz)
        self._sens = np.stack([np.arange(s.start, s.stop) for s in ix.contact_sensor_adr.values()])
        self.finger_lo, self.finger_hi = m.actuator_ctrlrange[ix.finger_act].T.copy()
        self._wq, self._wd = ix.wrist_qpos, ix.wrist_dof
        self._oq, self._od = ix.object_qpos, ix.object_dof
        # per world: object (index into objects), the physics drawn at its reset, the finger commands, the last pulse
        p0 = self.objects[0]
        self.object_ids = np.zeros(num_envs, np.int64)
        self._ctx = np.tile([p0.mass, p0.friction, com(p0)[2], sc.FINGER_KP, sc.FINGER_KV], (num_envs, 1))
        self.cmd = np.broadcast_to(m.qpos0[ix.finger_qpos].clip(self.finger_lo, self.finger_hi), (num_envs, NF)).copy()
        self.pulse = np.zeros((num_envs, 3))
        # per world: the time its clock should show, the control steps since its reset in MuJoCo's time (unstable())
        self._clock = self.time.copy()
        b.forward()

    # -------------------------------------------------------------- state
    def state(self) -> dict[str, np.ndarray]:
        """The current state of every world (see the module docstring), as copies."""
        q, v = self.qpos, self.qvel
        wq, oq = _unit(q[:, self._wq[3:]]), _unit(q[:, self._oq[3:]])
        Rw, Ro = nprot.quat_to_mat(wq), nprot.quat_to_mat(oq)
        sens = self.sensordata[:, self._sens]  # (N, 26, 4)
        ix = self.index
        return {
            "wrist_pos": q[:, self._wq[:3]], "wrist_quat": wq, "wrist_vel": _world_vel(Rw, v[:, self._wd]),
            "finger_q": q[:, ix.finger_qpos], "finger_qd": v[:, ix.finger_dof], "finger_cmd": self.cmd.copy(),
            "object_pos": q[:, self._oq[:3]], "object_quat": oq, "object_vel": _world_vel(Ro, v[:, self._od]),
            "contact": sens[..., 0] > 0, "contact_force": np.linalg.norm(sens[..., 1:], axis=-1),
            "finger_tau": self.actuator_force[:, ix.finger_act].copy(), "pulse": self.pulse.copy(),
        }  # fmt: skip

    def context(self) -> np.ndarray:
        """(N, 5) per-world physics, CONTEXT_FIELDS: object mass (kg), friction, CoM offset along the long axis from
        the geometric centre (m), finger PD stiffness (N m/rad) and damping (N m s/rad)."""
        return self._ctx.copy()

    # -------------------------------------------------------------- episodes
    def reset(self, ids: np.ndarray, object_ids: np.ndarray, wrist_pos: np.ndarray, wrist_quat: np.ndarray,
              finger_q: np.ndarray, object_in_wrist: np.ndarray,
              finger_cmd: np.ndarray | None = None) -> None:  # fmt: skip
        """Reset worlds ids (distinct, in any order; the other arguments give one row per id) into grasps:
        objects[object_ids] (0 <= id < len(objects)), the wrist (and its target) at wrist_pos / wrist_quat (wxyz), the
        fingers at finger_q with their commands (and ctrl) at finger_cmd, the grasp's squeezing targets (a row
        containing NaN, or None, commands finger_q instead; both are clipped to the joint ranges), the object at
        wrist o object_in_wrist (position, quaternion wxyz: the object's pose in the wrist frame), all at rest, the
        object hold released; redraws the worlds' randomization when randomizing, else sets the objects' own physics
        and the nominal gains. Contacts, forces and torques are then those of the reset state; the worlds' clocks,
        control step counts and MuJoCo warning counters start again (unstable())."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        k = len(ids)
        if len(np.unique(ids)) != k:
            raise ValueError("world ids must be distinct")
        oid = np.asarray(object_ids, np.int64).reshape(-1)
        wp = np.asarray(wrist_pos, np.float64).reshape(k, 3)
        wq = _unit(np.asarray(wrist_quat, np.float64).reshape(k, 4))
        fq = np.asarray(finger_q, np.float64).reshape(k, NF)
        ow = np.asarray(object_in_wrist, np.float64).reshape(k, 7)
        fc = None if finger_cmd is None else np.asarray(finger_cmd, np.float64).reshape(k, NF)
        if len(oid) != k:
            raise ValueError(f"{k} world ids for {len(oid)} object ids")
        if np.any((oid < 0) | (oid >= len(self.objects))):
            raise ValueError(f"object ids must index the env's {len(self.objects)} objects, got {oid.tolist()}")
        if k == 0:
            return
        order = np.argsort(ids)  # the batch takes world ids in increasing order
        ids, oid, wp, wq, fq, ow = ids[order], oid[order], wp[order], wq[order], fq[order], ow[order]
        fc = None if fc is None else fc[order]
        b, ix, m = self.batch, self.index, self.model
        objs = [self.objects[i] for i in oid]
        b.reset(ids, stage=mujoco.mjtStage.mjSTAGE_NONE)  # model defaults: zero velocities, xfrc, hold released
        self._clock[ids] = self.time[ids]  # 0, and no warnings: the clock and counters unstable() reads start again
        sc.assign_objects(b, m, ix, ids, objs)  # the object's own physics, then set_const
        if self.randomize:
            self._randomize(ids, objs)
        else:
            self._nominal_gains(ids)
            self._ctx[ids] = [[p.mass, p.friction, com(p)[2], sc.FINGER_KP, sc.FINGER_KV] for p in objs]
        self.object_ids[ids] = oid
        qpos = self.qpos
        qpos[ids[:, None], self._wq[None, :3]] = wp
        qpos[ids[:, None], self._wq[None, 3:]] = wq
        self.mocap_pos[ids, ix.mocap_id] = wp
        self.mocap_quat[ids, ix.mocap_id] = wq
        fq = np.clip(fq, self.finger_lo, self.finger_hi)  # the joint ranges (= the actuators' ctrlrange)
        qpos[ids[:, None], ix.finger_qpos[None, :]] = fq
        if fc is None:
            self.cmd[ids] = fq
        else:
            no_cmd = np.isnan(fc).any(-1, keepdims=True)
            self.cmd[ids] = np.where(no_cmd, fq, np.clip(fc, self.finger_lo, self.finger_hi))
        self.ctrl[ids[:, None], ix.finger_act[None, :]] = self.cmd[ids]
        qpos[ids[:, None], self._oq[None, :3]] = wp + np.einsum("nij,nj->ni", nprot.quat_to_mat(wq), ow[:, :3])
        qpos[ids[:, None], self._oq[None, 3:]] = _unit(quat_mul(wq, _unit(ow[:, 3:])))
        self.pulse[ids] = 0.0
        b.forward(ids)

    def _nominal_gains(self, ids: np.ndarray) -> None:
        """The nominal finger gains (6.0 / 0.14) for worlds ids, where earlier randomization made them per-world."""
        a = self.index.finger_act
        if self.batch.expanded("actuator_gainprm") is not None:
            self.batch.expand("actuator_gainprm")[ids[:, None], a[None, :], 0] = sc.FINGER_KP
        if self.batch.expanded("actuator_biasprm") is not None:
            bp = self.batch.expand("actuator_biasprm")
            bp[ids[:, None], a[None, :], 1] = -sc.FINGER_KP
            bp[ids[:, None], a[None, :], 2] = -sc.FINGER_KV

    def _randomize(self, ids: np.ndarray, objs: list[ObjectParams]) -> None:
        """Table S1 for worlds ids: object mass, friction and CoM, finger PD gains; then scene.set_const."""
        b, ix, rng, k = self.batch, self.index, self.rng, len(ids)
        mass, friction = rng.uniform(*MASS_RANGE, k), rng.uniform(*FRICTION_RANGE, k)
        com_frac, kp, kd = rng.uniform(*COM_RANGE, k), rng.uniform(*KP_RANGE, k), rng.uniform(*KD_RANGE, k)
        length = np.array([p.length for p in objs])
        offset = (com_frac - 0.5) * length
        ob, g, a = ix.object_body, ix.object_geom, ix.finger_act
        own = np.array([p.mass for p in objs])
        inertia = b.expand("body_inertia")
        inertia[ids, ob] *= (mass / own)[:, None]  # assign_objects wrote the inertia at the object's own mass
        b.expand("body_mass")[ids, ob] = mass
        ipos = np.zeros((k, 3))
        ipos[:, 2] = offset
        b.expand("body_ipos")[ids, ob] = ipos
        b.expand("geom_friction")[ids, g, 0] = friction
        gp, bp = b.expand("actuator_gainprm"), b.expand("actuator_biasprm")
        gp[ids[:, None], a[None, :], 0] = kp[:, None]
        bp[ids[:, None], a[None, :], 1] = -kp[:, None]
        bp[ids[:, None], a[None, :], 2] = -kd[:, None]
        sc.set_const(b, ix, ids)
        self._ctx[ids] = np.stack((mass, friction, offset, kp, kd), -1)

    # -------------------------------------------------------------- control
    def step(self, action: np.ndarray) -> dict[str, np.ndarray]:
        """One 20 Hz control step of every world with actions (N, 26) (clipped to [-1, 1]); returns state()."""
        a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        if a.shape != (self.N, NUM_ACTIONS):
            raise ValueError(f"action shape {a.shape}, expected {(self.N, NUM_ACTIONS)}")
        ix, mid = self.index, self.index.mocap_id
        q = self.qpos
        # the target, anchored on the measured wrist pose (also under ramp / soft, where the wrist may still lag the
        # previous target)
        p, wq, dq = q[:, self._wq[:3]], _unit(q[:, self._wq[3:]]), rotvec_quat(WRIST_ROT_STEP * a[:, 3:6])
        if self.action_frame == "wrist":  # increments in the wrist's own frame: p + R dp, q (x) dq
            pos = p + np.einsum("nij,nj->ni", nprot.quat_to_mat(wq), self.wrist_pos_step * a[:, :3])
            quat = _unit(quat_mul(wq, dq))
        else:  # in the world frame: p + dp, dq (x) q
            pos, quat = p + self.wrist_pos_step * a[:, :3], _unit(quat_mul(dq, wq))
        ramp = self._ramp_steps is not None
        if ramp:  # from the previous target (the mocap's pose: the last step's target, or the reset pose)
            prev = self.mocap_pos[:, mid].copy(), self.mocap_quat[:, mid].copy()
        else:
            self.mocap_pos[:, mid], self.mocap_quat[:, mid] = pos, quat
        self.cmd = np.clip(self.cmd + FINGER_STEP * a[:, 6:], self.finger_lo, self.finger_hi)
        self.ctrl[:, ix.finger_act] = self.cmd
        if self.randomize:
            on = self.rng.random(self.N) < PULSE_PROB
            std = PULSE_STD_PER_KG * self._ctx[:, 0]
            self.pulse = self.rng.standard_normal((self.N, 3)) * (std * on)[:, None]
        else:  # no pulses: also none left over from steps taken while randomize was on
            self.pulse = np.zeros((self.N, 3))
        self.xfrc[:, ix.object_body, :3] = self.pulse
        if ramp:
            self._ramp(*prev, pos, quat)
        else:
            self.batch.step(nstep=self.decimation)
        self.xfrc[:, ix.object_body, :3] = 0.0  # the pulse ends with the step (also for direct batch.step calls)
        for _ in range(self.decimation):  # as mj_step advances the clock: one timestep at a time
            self._clock += self._dt
        return self.state()

    def _ramp(self, p0: np.ndarray, q0: np.ndarray, p1: np.ndarray, q1: np.ndarray) -> None:
        """wrist_track "ramp" / "rampK": the control step's physics steps one at a time, the wrist target moved before
        physics step k (of the ramp's n = K, or all 6) from the previous target (p0, q0) towards the new one (p1, q1):
        p0 + (k / n) (p1 - p0) and the slerp q0 (x) exp((k / n) log(q0^-1 (x) q1)), the shorter way round; from
        physics step n on it is (p1, q1) itself."""
        mid, n = self.index.mocap_id, self._ramp_steps
        rv = quat_rotvec(quat_mul(q0 * np.array([1.0, -1.0, -1.0, -1.0]), q1))
        for k in range(1, self.decimation + 1):
            if k < n:
                f = k / n
                self.mocap_pos[:, mid] = p0 + f * (p1 - p0)
                self.mocap_quat[:, mid] = _unit(quat_mul(q0, rotvec_quat(f * rv)))
            else:
                self.mocap_pos[:, mid], self.mocap_quat[:, mid] = p1, q1
            self.batch.step(nstep=1)

    def unstable(self) -> np.ndarray:
        """(N,) bool: the worlds whose simulation broke (see the module docstring): a non-finite qpos or qvel, the
        object or wrist origin beyond UNSTABLE_DIST of the workspace centre, an object linear-velocity axis or a
        finger joint beyond UNSTABLE_VEL, or a reset MuJoCo made after a bad value (the clock behind the control steps
        since the world's reset, or MuJoCo's bad-value warnings). Direct env.batch steps are not instabilities."""
        return np.logical_or.reduce(list(self.unstable_causes().values()))

    def unstable_causes(self) -> dict[str, np.ndarray]:
        """{cause: (N,) bool} for UNSTABLE_CAUSES, unstable()'s criteria apart: nonfinite (qpos or qvel), far (the
        object or wrist origin beyond UNSTABLE_DIST), fast (an object linear-velocity axis or a finger joint beyond
        UNSTABLE_VEL), clock (behind the expected time), warning (MuJoCo's bad-value counters)."""
        q, v, ix = self.qpos, self.qvel, self.index
        centre = np.asarray(sc.WORKSPACE_CENTRE)
        with np.errstate(invalid="ignore", over="ignore"):
            bad = ~(np.isfinite(q).all(-1) & np.isfinite(v).all(-1))
            far = (np.linalg.norm(q[:, self._oq[:3]] - centre, axis=-1) > UNSTABLE_DIST) | (
                np.linalg.norm(q[:, self._wq[:3]] - centre, axis=-1) > UNSTABLE_DIST
            )
            fast = (np.abs(v[:, self._od[:3]]) > UNSTABLE_VEL).any(-1) | (
                np.abs(v[:, ix.finger_dof]) > UNSTABLE_VEL
            ).any(-1)
        behind = self.time < self._clock - CLOCK_TOL
        reset_by_mujoco = (self.batch.warning[:, _RESET_WARNINGS, 1] > 0).any(-1)
        return dict(zip(UNSTABLE_CAUSES, (bad, far, fast, behind, reset_by_mujoco)))
