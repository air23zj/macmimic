# SPDX-License-Identifier: Apache-2.0
"""DexGO's state layout, goal errors, observation encoding, reward, drop rule and success criteria (arXiv 2611.36195,
implemented from the paper's description; DexGO has released no code), in NumPy for the simulator and in MLX for
imagination. The simulator scores real steps with the NumPy functions (float64) and the world-model learner
differentiates through the MLX ones (float32); the two compute the same formulas (test_dexgo_reward's parity test).

State x (STATE_DIM = 76), unpack():
    q 0:20, qd 20:40                         finger joints and velocities
    pC 40:43, RC 43:52, vC 52:55, wC 55:58   the object in the wrist frame: pose, and its world velocities expressed in
                                             the wrist frame (|vC|, |wC| are the object's speeds)
    pW 58:61, RW 61:70, vW 70:73, wW 73:76   the wrist in the world: pose and world velocities
The first 58 channels are dex.mdp's layout (with the wrist frame as its palm frame), so integrate() / difference()
reuse dex.mdp's for them. Delta d (DELTA_DIM = 64): dex.mdp's 52 channels, then the wrist's in the pre-step wrist frame,
(R^T (p1 - p), so3_log(R^T R1), R^T (v1 - v), R^T (w1 - w)): invariant to the wrist's world pose.

Goal: G_p, G_R (the object's world target), C_p, C_R (its target in the wrist frame), q_goal (the target joints); the
implied wrist target is H* = G* (C*)^-1. Rotation errors are angles |so3_log(R_a^T R_b)| through the quaternion, so
they reach pi without collapsing (an arccos-of-trace log loses them there).

Errors (the paper's E_t): eps = d / s with s_p = 1 cm, s_r = 10 deg; psi(e) = e for e <= kappa, else
kappa (1 + log(e / kappa)), kappa 5 (position) and 1.5 (rotation); P = mean_j ([|q_j - q*_j| - 5 deg]_+ / 10 deg)^2;
E = ||(psi(eps_pH), psi(eps_rH), eps_pC, eps_rC, P)||_2.

Reward (per control step, not times dt): r = r_kernel + r_cover + r_torque + r_smooth + r_drop (REWARD_TERMS) with
    r_kernel = exp(-E^2 / (2 sigma^2)), r_cover = 0.075 c (c the mean fingertip contact), r_torque = -0.01 ||tau||^2,
    r_smooth = -7e-4 ||a - 2 a1 + a2||^2, r_drop = -30 drop (a 0/1 flag in the simulator, a probability in imagination).
The wide goal kernel (ruling P3-h; --goal_kernel_wide W, a deviation from the paper's reward, off by default): with
W > 0, r_kernel = (exp(-E^2 / (2 sigma^2)) + exp(-E^2 / (2 W^2))) / 2 (goal_kernel), the same maximum 1 at E = 0. At the
curriculum's narrow widths the paper's kernel has no slope at the typical errors, and the world-model learner's actor
follows the reward's gradient (not the paper's PPO); the wide kernel keeps a pull towards the goal there. The
simulator and imagination take the same W (DexGoTaskEnv's and DexGoLearner's goal_kernel_wide).
The torque weight (ruling P3-t; --torque_weight, default W_TORQUE = 0.01, the paper's): r_torque = -torque_weight
||tau||^2 in the simulator's and imagination's reward alike; a lower one lets the policy hold its grip harder, which
MuJoCo's softer contacts plausibly need more than the paper's simulator (a recorded deviation, not the default).
The drop penalty (ruling P3-u; --drop_penalty, default R_DROP = -30, the paper's; <= 0): r_drop = drop_penalty drop in
both rewards; drops cap the trained policy and in imagination the term is a small part of the objective, so a larger
penalty (a recorded deviation, not the default) makes the policy weigh them.

Drop (my call, plan Call 2): the object centre more than 15 cm (wrist frame) from the segment [anchor, C*_p], the anchor
being its position when the current goal started, or 10 steps without any contact. Imagination's soft version replaces
both comparisons with sigmoids (temperatures 5 mm and 0.25 steps) and the counter with (nc + 1) prod(1 - p) over the
contact probabilities p.

Success (evaluation, held SUCCESS_STEPS steps): the object's world pose within the tolerances of G*, its wrist-frame
pose within them of C*, P within its limit, at least 2 fingers in contact, the object slower than 2 cm/s and
0.4 rad/s.

MLX norms are exact but gradient-safe at 0 (the square root evaluated at a safe value where the squared norm is 0), and
branches not taken are evaluated at safe arguments, so no infinite derivative meets a where's 0.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from ... import nprot
from ...rotations import T, mm3, mv3, so3_exp, so3_log, sum_last
from .. import mdp
from . import scene as sc

NJ = 20
STATE_DIM = 76
DELTA_DIM = 64
SLICES = {"q": (0, 20), "qd": (20, 40), "pC": (40, 43), "RC": (43, 52), "vC": (52, 55), "wC": (55, 58),
          "pW": (58, 61), "RW": (61, 70), "vW": (70, 73), "wW": (73, 76)}  # fmt: skip
GOAL_KEYS = ("G_p", "G_R", "C_p", "C_R", "q_goal")

# encoding f(x) = x / |x| log(1 + min(|x|, d_max) / d_0) / log(1 + d_max / d_0): (d_0, d_max) per error group
ENC = {"G_p": (0.01, 0.3), "G_r": (0.1, math.pi), "C_p": (0.001, 0.3), "C_r": (0.01, math.pi),
       "H_p": (0.01, 0.3), "H_r": (0.01, math.pi), "geo": (0.002, 0.15)}  # fmt: skip
_SERIES_U = 1e-3  # below |x| / d_0 = u, log(1 + u) / u takes its series 1 - u / 2 + u^2 / 3 (error < u^3 / 4)

# goal errors
S_P = 0.01  # m
S_R = math.radians(10)
KAPPA_P = 5.0
KAPPA_R = 1.5
Q_DEAD = math.radians(5)
Q_SCALE = math.radians(10)

# reward
REWARD_TERMS = ("kernel", "cover", "torque", "smooth", "drop")  # the additive terms: r is their sum
W_COVER = 0.075
W_TORQUE = 0.01
W_SMOOTH = 7e-4
R_DROP = -30.0
GOAL_KERNEL_WIDE_OFF = 0.0  # goal_kernel's wide width: 0 is off, the paper's reward

# drop rule
DROP_DIST = 0.15  # m from the [anchor, C*_p] segment, in the wrist frame
DROP_NO_CONTACT = 10  # steps without any contact
SOFT_DIST_TEMP = 0.005  # m (my call)
SOFT_NC_TEMP = 0.25  # steps (ruling T2-b): d ~ 0.12 at 9 steps without contact, ~ 0.88 at 10

# success
SUCCESS_STEPS = 5
EVAL_CRITERIA = {"default": (0.005, math.radians(5), 0.5), "relaxed": (0.010, math.radians(10), 1.0)}  # m, rad, P
EVAL_MIN_FINGERS = 2
EVAL_MAX_V = 0.02  # m/s
EVAL_MAX_W = 0.4  # rad/s

# contact channels (scene.SENSOR_BODIES' order): the five tips first; a finger's channels are its tip and its links
_SENSOR_KEYS = list(sc.SENSOR_BODIES)
NUM_TIPS = 5
if _SENSOR_KEYS[:NUM_TIPS] != [f"tip{f}" for f in range(1, 6)]:
    raise ValueError(f"scene.SENSOR_BODIES must start with tip1..tip5, got {_SENSOR_KEYS[:NUM_TIPS]}")
FINGER_CHANNELS = np.array([[_SENSOR_KEYS.index(k) for k in (f"tip{f}", *(f"link{f}_{j}" for j in range(1, 5)))]
                            for f in range(1, 6)])  # fmt: skip


# ------------------------------------------------------------------ state layout
def unpack(x):
    """x (..., 76) -> {q, qd, pC, RC (..., 3, 3), vC, wC, pW, RW (..., 3, 3), vW, wW}. Slices only: NumPy or MLX."""
    lead = tuple(x.shape[:-1])
    out = {}
    for k, (a, b) in SLICES.items():
        v = x[..., a:b]
        out[k] = v.reshape(lead + (3, 3)) if b - a == 9 else v
    return out


def _mv_np(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", R, v)


def _mtv_np(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R^T v."""
    return np.einsum("...ji,...j->...i", R, v)


def _T_np(R: np.ndarray) -> np.ndarray:
    return np.swapaxes(R, -1, -2)


def pack_state(s: dict) -> np.ndarray:
    """(N, 76) float32 state of a DexGoEnv state() dict (computed in float64)."""
    keys = ("wrist_pos", "wrist_quat", "wrist_vel", "finger_q", "finger_qd", "object_pos", "object_quat", "object_vel")
    f = {k: np.asarray(s[k], np.float64) for k in keys}
    pW, RW = f["wrist_pos"], nprot.quat_to_mat(f["wrist_quat"])
    RO = nprot.quat_to_mat(f["object_quat"])
    n = pW.shape[0]
    pC = _mtv_np(RW, f["object_pos"] - pW)
    RC = _T_np(RW) @ RO
    vC, wC = _mtv_np(RW, f["object_vel"][:, :3]), _mtv_np(RW, f["object_vel"][:, 3:])
    x = np.concatenate((f["finger_q"], f["finger_qd"], pC, RC.reshape(n, 9), vC, wC, pW, RW.reshape(n, 9),
                        f["wrist_vel"][:, :3], f["wrist_vel"][:, 3:]), -1)  # fmt: skip
    return x.astype(np.float32)


def integrate(x: mx.array, d: mx.array) -> mx.array:
    """x + delta (..., 64): channels 0:52 as dex.mdp.integrate (the object in the wrist frame, R <- R exp(d_rot)); the
    wrist's 52:64 in its pre-step frame: p + R dp, R exp(dr), v + R dv, w + R dw."""
    head = mdp.integrate(x[..., :58], d[..., :52])
    u = unpack(x)
    RW = u["RW"]
    pW = u["pW"] + mv3(RW, d[..., 52:55])
    RW1 = mm3(RW, so3_exp(d[..., 55:58]))
    vW = u["vW"] + mv3(RW, d[..., 58:61])
    wW = u["wW"] + mv3(RW, d[..., 61:64])
    return mx.concatenate((head, pW, RW1.reshape(RW1.shape[:-2] + (9,)), vW, wW), -1)


def difference(x: mx.array, x1: mx.array) -> mx.array:
    """The delta (..., 64) that integrate() maps x to x1."""
    head = mdp.difference(x[..., :58], x1[..., :58])
    u, u1 = unpack(x), unpack(x1)
    Rt = T(u["RW"])
    return mx.concatenate((head, mv3(Rt, u1["pW"] - u["pW"]), so3_log(mm3(Rt, u1["RW"])), mv3(Rt, u1["vW"] - u["vW"]),
                           mv3(Rt, u1["wW"] - u["wW"])), -1)  # fmt: skip


# ------------------------------------------------------------------ gradient-safe helpers
def _sqrt0(s: mx.array) -> mx.array:
    """sqrt(s) for s >= 0, exactly 0 at 0 with a zero (not infinite) gradient there."""
    pos = s > 0
    return mx.where(pos, mx.sqrt(mx.where(pos, s, 1.0)), 0.0)


def _norm(v: mx.array) -> mx.array:
    return _sqrt0(sum_last(v * v))


def _norm_np(v: np.ndarray) -> np.ndarray:
    return np.sqrt((v * v).sum(-1))


def rot_angle_np(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Angle (rad, in [0, pi]) between orientations: |so3_log(Ra^T Rb)|."""
    return _norm_np(nprot.so3_log(_T_np(Ra) @ Rb))


def rot_angle(Ra: mx.array, Rb: mx.array) -> mx.array:
    """MLX rot_angle_np: |so3_log(Ra^T Rb)|, with finite gradients at 0 and pi."""
    return _norm(so3_log(mm3(T(Ra), Rb)))


# ------------------------------------------------------------------ goal
def _goal_np(goal: dict) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(goal[k], np.float64) for k in GOAL_KEYS)


def hand_target_np(goal: dict) -> tuple[np.ndarray, np.ndarray]:
    """(H_p, H_R): the wrist pose that holds the object at C* with the object at G*, H* = G* (C*)^-1."""
    G_p, G_R, C_p, C_R, _ = _goal_np(goal)
    H_R = G_R @ _T_np(C_R)
    return G_p - _mv_np(H_R, C_p), H_R


def hand_target(mem: dict) -> tuple[mx.array, mx.array]:
    """MLX hand_target_np of the goal fields of mem."""
    H_R = mm3(mem["G_R"], T(mem["C_R"]))
    return mem["G_p"] - mv3(H_R, mem["C_p"]), H_R


# ------------------------------------------------------------------ encoding
def encode_np(v: np.ndarray, d0: float, dmax: float) -> np.ndarray:
    """f(v) over the last axis: v / |v| log(1 + min(|v|, d_max) / d_0) / log(1 + d_max / d_0); f(0) = 0."""
    v = np.asarray(v, np.float64)
    r = np.sqrt((v * v).sum(-1, keepdims=True))
    u = r / d0
    small = u < _SERIES_U
    rs = np.where(small, d0, r)  # a safe radius for the branch not taken
    g = np.where(small, (1 - u / 2 + u * u / 3) / d0, np.log1p(np.minimum(rs, dmax) / d0) / rs)
    return v * (g / math.log1p(dmax / d0))


def encode(v: mx.array, d0: float, dmax: float) -> mx.array:
    """MLX encode_np: f(0) = 0 with the finite gradient 1 / (d_0 log(1 + d_max / d_0)) there."""
    r = _sqrt0(sum_last(v * v, keepdims=True))
    u = r / d0
    small = u < _SERIES_U
    rs = mx.where(small, d0, r)
    g = mx.where(small, (1 - u / 2 + u * u / 3) / d0, mx.log1p(mx.minimum(rs, dmax) / d0) / rs)
    return v * (g / math.log1p(dmax / d0))


# ------------------------------------------------------------------ errors
def psi_np(e, kappa: float) -> np.ndarray:
    """e for e <= kappa, else kappa (1 + log(e / kappa)): continuous with slope 1 at kappa."""
    e = np.asarray(e, np.float64)
    return np.where(e <= kappa, e, kappa * (1 + np.log(np.maximum(e, kappa) / kappa)))


def psi(e: mx.array, kappa: float) -> mx.array:
    return mx.where(e <= kappa, e, kappa * (1 + mx.log(mx.maximum(e, kappa) / kappa)))


def joint_error_np(q: np.ndarray, q_goal: np.ndarray) -> np.ndarray:
    """P = mean_j ([|q_j - q*_j| - 5 deg]_+ / 10 deg)^2."""
    dev = np.maximum(np.abs(q - q_goal) - Q_DEAD, 0.0) / Q_SCALE
    return (dev * dev).mean(-1)


def joint_error(q: mx.array, q_goal: mx.array) -> mx.array:
    dev = mx.maximum(mx.abs(q - q_goal) - Q_DEAD, 0.0) / Q_SCALE
    return (dev * dev).mean(-1)


def errors_np(x: np.ndarray, goal: dict) -> dict[str, np.ndarray]:
    """{eps_pH, eps_rH, eps_pC, eps_rC, P} of states x (..., 76) (float64): the wrist against H*, the object's
    wrist-frame pose against C* (eps = distance / s_p, angle / s_r) and the joints against q*."""
    u = unpack(np.asarray(x, np.float64))
    _, _, C_p, C_R, q_goal = _goal_np(goal)
    H_p, H_R = hand_target_np(goal)
    return {"eps_pH": _norm_np(u["pW"] - H_p) / S_P, "eps_rH": rot_angle_np(u["RW"], H_R) / S_R,
            "eps_pC": _norm_np(u["pC"] - C_p) / S_P, "eps_rC": rot_angle_np(u["RC"], C_R) / S_R,
            "P": joint_error_np(u["q"], q_goal)}  # fmt: skip


def errors(x: mx.array, mem: dict) -> dict[str, mx.array]:
    """MLX errors_np, the goal from mem's G_p, G_R, C_p, C_R, q_goal."""
    u = unpack(x)
    H_p, H_R = hand_target(mem)
    return {"eps_pH": _norm(u["pW"] - H_p) / S_P, "eps_rH": rot_angle(u["RW"], H_R) / S_R,
            "eps_pC": _norm(u["pC"] - mem["C_p"]) / S_P, "eps_rC": rot_angle(u["RC"], mem["C_R"]) / S_R,
            "P": joint_error(u["q"], mem["q_goal"])}  # fmt: skip


def kernel_error_np(e: dict) -> np.ndarray:
    """E_t = ||(psi(eps_pH), psi(eps_rH), eps_pC, eps_rC, P)||_2."""
    return np.sqrt(psi_np(e["eps_pH"], KAPPA_P) ** 2 + psi_np(e["eps_rH"], KAPPA_R) ** 2 + e["eps_pC"] ** 2
                   + e["eps_rC"] ** 2 + e["P"] ** 2)  # fmt: skip


def kernel_error(e: dict) -> mx.array:
    return _sqrt0(psi(e["eps_pH"], KAPPA_P) ** 2 + psi(e["eps_rH"], KAPPA_R) ** 2 + e["eps_pC"] ** 2 + e["eps_rC"] ** 2
                  + e["P"] ** 2)  # fmt: skip


# ------------------------------------------------------------------ reward
def check_wide(wide) -> float:
    """The wide goal kernel's width W as a float: finite and >= 0 (0: off), else ValueError."""
    w = float(wide)
    if not (math.isfinite(w) and w >= 0):
        raise ValueError(f"goal_kernel_wide: a finite width >= 0 (0: off, the paper's reward), got {wide!r}")
    return w


def check_torque_weight(w) -> float:
    """The torque term's weight as a float: finite and >= 0 (0: no torque cost), else ValueError."""
    v = float(w)
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"torque_weight: a finite weight >= 0 (the paper's: {W_TORQUE}), got {w!r}")
    return v


def check_drop_penalty(r) -> float:
    """The drop's reward as a float: finite and <= 0 (0: no drop cost), else ValueError."""
    v = float(r)
    if not (math.isfinite(v) and v <= 0):
        raise ValueError(f"drop_penalty: a finite reward <= 0 (the paper's: {R_DROP}), got {r!r}")
    return v


def goal_kernel_np(E, sigma, wide: float = GOAL_KERNEL_WIDE_OFF) -> np.ndarray:
    """The goal term r_kernel of errors E at the width sigma: the paper's exp(-E^2 / (2 sigma^2)); with wide W > 0
    (ruling P3-h, a deviation from the paper) the mean of it and exp(-E^2 / (2 W^2)). Float64."""
    E, sigma = np.asarray(E, np.float64), np.asarray(sigma, np.float64)
    k = np.exp(-E * E / (2 * sigma * sigma))
    if wide > 0:
        k = (k + np.exp(-E * E / (2 * wide * wide))) / 2
    return k


def goal_kernel(E: mx.array, sigma, wide: float = GOAL_KERNEL_WIDE_OFF) -> mx.array:
    """MLX goal_kernel_np (wide a Python float: a constant of a compiled update)."""
    k = mx.exp(-E * E / (2 * sigma * sigma))
    if wide > 0:
        k = (k + mx.exp(-E * E / (2 * wide * wide))) / 2
    return k


def reward_np(x1, goal: dict, sigma, action, a1, a2, contact, tau, drop,
              wide: float = GOAL_KERNEL_WIDE_OFF,
              torque_weight: float = W_TORQUE,
              drop_penalty: float = R_DROP) -> tuple[np.ndarray, dict, np.ndarray]:  # fmt: skip
    """Step reward at the post-step state x1: the kernel width sigma, this step's action and the two before (a1, a2),
    the 26 contact flags, the finger torques (20) and the drop flag; wide: the wide goal kernel's width (goal_kernel_np;
    0: the paper's reward); torque_weight: the torque term's weight (check_torque_weight); drop_penalty: the
    drop's reward (check_drop_penalty). Returns (r, terms, E), float64 (N,): terms holds the REWARD_TERMS, whose sum is
    r; E is E_t (for the curriculum's checks, not a reward term; wide leaves it alone)."""
    torque_weight = check_torque_weight(torque_weight)
    drop_penalty = check_drop_penalty(drop_penalty)
    E = kernel_error_np(errors_np(x1, goal))
    sigma = np.asarray(sigma, np.float64)
    a, a1, a2, tau = (np.asarray(v, np.float64) for v in (action, a1, a2, tau))
    jerk = a - 2 * a1 + a2
    terms = {"kernel": goal_kernel_np(E, sigma, wide),
             "cover": W_COVER * np.asarray(contact, np.float64)[..., :NUM_TIPS].mean(-1),
             "torque": -torque_weight * (tau * tau).sum(-1),
             "smooth": -W_SMOOTH * (jerk * jerk).sum(-1),
             "drop": drop_penalty * np.asarray(drop, np.float64)}  # fmt: skip
    return sum(terms[k] for k in REWARD_TERMS), terms, E


def reward(x1: mx.array, mem: dict, action: mx.array, contact: mx.array, tau: mx.array, drop: mx.array,
           wide: float = GOAL_KERNEL_WIDE_OFF, torque_weight: float = W_TORQUE,
           drop_penalty: float = R_DROP):  # fmt: skip
    """MLX reward_np: sigma, a1 and a2 from mem; contact (..., 26) flags or probabilities, drop a flag or probability;
    wide, torque_weight and drop_penalty Python floats (goal_kernel; check_torque_weight;
    check_drop_penalty). Returns (r, terms, E)."""
    torque_weight = check_torque_weight(torque_weight)
    drop_penalty = check_drop_penalty(drop_penalty)
    E = kernel_error(errors(x1, mem))
    sigma = mem["sigma"]
    jerk = action - 2 * mem["a1"] + mem["a2"]
    terms = {"kernel": goal_kernel(E, sigma, wide),
             "cover": W_COVER * contact[..., :NUM_TIPS].astype(x1.dtype).mean(-1),
             "torque": -torque_weight * (tau * tau).sum(-1),
             "smooth": -W_SMOOTH * (jerk * jerk).sum(-1),
             "drop": drop_penalty * drop.astype(x1.dtype)}  # fmt: skip
    return sum(terms[k] for k in REWARD_TERMS), terms, E


# ------------------------------------------------------------------ drop rule
def seg_distance(p, a, b):
    """Distance from points p to the segments [a, b] (..., 3). With any MLX argument: MLX (the others converted to its
    dtype), exact, with finite gradients on the segment and for a == b; else NumPy, float64."""
    ref = next((v for v in (p, a, b) if isinstance(v, mx.array)), None)
    if ref is not None:
        p, a, b = (v if isinstance(v, mx.array) else mx.array(np.asarray(v), dtype=ref.dtype) for v in (p, a, b))
        ab, ap = b - a, p - a
        t = mx.clip(sum_last(ap * ab) / mx.maximum(sum_last(ab * ab), 1e-12), 0.0, 1.0)
        return _norm(ap - t[..., None] * ab)
    p, a, b = (np.asarray(v, np.float64) for v in (p, a, b))
    ab, ap = b - a, p - a
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    return _norm_np(ap - t[..., None] * ab)


def no_contact_np(nc, contact) -> np.ndarray:
    """The no-contact counter after a step: 0 if any of the 26 channels is in contact, else nc + 1."""
    return np.where(np.asarray(contact).astype(bool).any(-1), 0, np.asarray(nc) + 1)


def drop_np(x1, anchor, C_p, nc1) -> np.ndarray:
    """(N,) bool: the object centre more than DROP_DIST from the segment [anchor, C*_p] (wrist frame), or nc1 (the
    counter after this step) at DROP_NO_CONTACT steps."""
    pC = unpack(np.asarray(x1, np.float64))["pC"]
    return (seg_distance(pC, anchor, C_p) > DROP_DIST) | (np.asarray(nc1) >= DROP_NO_CONTACT)


def soft_drop(x1: mx.array, mem: dict, p: mx.array) -> tuple[mx.array, mx.array]:
    """Imagination's drop probability d and counter nc1 = (nc + 1) prod(1 - p) from the contact probabilities
    p (..., 26): d = 1 - (1 - sigmoid((dist - 0.15) / 0.005)) (1 - sigmoid((nc1 - 9.5) / 0.25)), dist the object's
    seg_distance to [anchor, C_p]; anchor, C_p and no_contact from mem."""
    nc1 = (mem["no_contact"] + 1) * mx.prod(1 - p, -1)
    dist = seg_distance(unpack(x1)["pC"], mem["anchor"], mem["C_p"])
    keep_dist = 1 - mx.sigmoid((dist - DROP_DIST) / SOFT_DIST_TEMP)
    keep_nc = 1 - mx.sigmoid((nc1 - (DROP_NO_CONTACT - 0.5)) / SOFT_NC_TEMP)
    return 1 - keep_dist * keep_nc, nc1


# ------------------------------------------------------------------ success
def fingers_in_contact_np(contact) -> np.ndarray:
    """(N,) int: the fingers whose tip or any of whose links is in contact."""
    c = np.asarray(contact).astype(bool)
    return c[..., FINGER_CHANNELS].any(-1).sum(-1).astype(np.int64)


def eval_ok_np(x, goal: dict, contact, criteria) -> np.ndarray:
    """(N,) bool, one step's success check: criteria (position m, angle rad, P limit) or an EVAL_CRITERIA name. The
    object's world pose within them of G*, its wrist-frame pose within them of C*, P within its limit, at least
    EVAL_MIN_FINGERS fingers in contact, the object slower than EVAL_MAX_V and EVAL_MAX_W."""
    pos_tol, ang_tol, p_max = EVAL_CRITERIA[criteria] if isinstance(criteria, str) else criteria
    u = unpack(np.asarray(x, np.float64))
    G_p, G_R, C_p, C_R, q_goal = _goal_np(goal)
    p_obj, R_obj = u["pW"] + _mv_np(u["RW"], u["pC"]), u["RW"] @ u["RC"]
    ok = (_norm_np(p_obj - G_p) <= pos_tol) & (rot_angle_np(R_obj, G_R) <= ang_tol)
    ok &= (_norm_np(u["pC"] - C_p) <= pos_tol) & (rot_angle_np(u["RC"], C_R) <= ang_tol)
    ok &= joint_error_np(u["q"], q_goal) <= p_max
    ok &= fingers_in_contact_np(contact) >= EVAL_MIN_FINGERS
    ok &= (_norm_np(u["vC"]) < EVAL_MAX_V) & (_norm_np(u["wC"]) < EVAL_MAX_W)
    return ok
