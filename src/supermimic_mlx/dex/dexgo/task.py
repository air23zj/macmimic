# SPDX-License-Identifier: Apache-2.0
"""DexGO's task model (arXiv 2611.36195, implemented from the paper's description; DexGO has released no code): the
hand's kinematics, the actor's 141-value observation, the critic's privileged input and the per-world task memory, in
MLX, shared by the simulator (one compiled call per control step) and imagination (differentiated through). The state
layout, goal errors, encoding, reward and drop rule are reward.py's.

Frames. Everything the policy and the critic see is in the wrist frame (plan Call 9: errors are "target minus
current", expressed in the wrist frame). The palm (Wuji Hand 2's root, "right_palm_link") sits at the wrist body's
origin with identity rotation, so HandKinematics' palm frame is the wrist frame. Gravity enters as its direction in
the wrist frame; no world position or yaw appears anywhere, so turning the whole scene about world z leaves the
observation and the critic input unchanged (Review Focus 1).

Actor observation (OBS_DIM = 141, OBS_SLICES):
    eG 0:6        encode_G(e^G), e^G = (R_W^T (G_p - p_obj), R_W^T so3_log(G_R R_obj^T)): the object against G*
    eC 6:12       encode_C(e^C), e^C = (C_p - pC, so3_log(C_R RC^T)): the object in the hand against C*
    eH 12:18      encode_H(e^H), e^H = (R_W^T (H_p - pW), so3_log(R_W^T H_R)): the wrist against H* = G* (C*)^-1
    eq 18:38      q* - q
    geo 38:98     encode_geo of the 20 local-geometry vectors (each its own 3-vector)
    q 98:118      the finger joints
    pd 118:138    cmd - q, the PD tracking error
    gravity 138:141   R_W^T (0, 0, -1)
encode_X is reward.encode with reward.ENC's (d_0, d_max) of the group (the position and rotation halves apart). The
finger observation noise, U(+-0.02 rad) per joint (Table S1), is drawn on q before every slice derived from q (eq,
geo, q, pd); the goal slices and gravity are noise-free.

Local geometry (plan Call 9): for each of the 20 finger links, the vector from its inertial centre (body_ipos) to the
nearest of the object's 512 surface points (objects.surface_points, seed 0), in the wrist frame. The nearest point is
chosen without a gradient; the gradient flows through the chosen point (the object's pose) and the link (q).

Critic input (CRITIC_DIM = 262, CRITIC_SLICES): the noise-free observation, then the contacts reported with the
state (flags in the simulator, predicted probabilities in imagination: plan Call 3), xi, the object's velocities and
the wrist's in the wrist frame, sigma / 10, the task one-hot, a1, a2, no_contact / 10, age / 600 and the drop
distance seg_distance(pC, anchor, C*_p): the reward's Markov terms.

Context xi (XI_DIM = 12): DexGoEnv.context() (mass, friction, CoM offset, kp, kd), then shape_features (7) of the
world's object: 123 objects share one world model and one policy (plan Call 4).

Memory (MEM_DIMS, MEM_DIM = 164; a dict of arrays, flatten_memory / unflatten_memory): the goal (G*, C*, q*), the
kernel width sigma, the task one-hot, the object's index into the env's object list, the drop rule's anchor (the
object's wrist-frame position when the current goal started); then what advance() keeps up to date: the finger
command in force, the two previous actions, the contacts reported with the current state, the steps without contact
and the episode's age in control steps.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mujoco
import numpy as np

from ...rotations import T, mm3, mv3, so3_log, sum_last
from ..kinematics import HandKinematics
from . import reward as rw
from . import scene as sc
from .env import CONTEXT_FIELDS, FINGER_STEP, NUM_ACTIONS, NUM_CONTACTS, WRIST_POS_STEP, WRIST_ROT_STEP
from .objects import SECTIONS, ObjectParams, surface_points

NJ = 20
NUM_TASKS = 15
NUM_POINTS = 512
DT = 0.05  # s per control step (6 physics steps of 1/120 s)
PALM_BODY = "right_palm_link"
LINK_BODIES = tuple(f"right_finger{f}_link{j}" for f in range(1, 6) for j in range(1, 5))  # FINGER_JOINTS' order
FINGER_NOISE = 0.02  # rad, U(+-) per joint on the observed q (Table S1)
TORQUE_LIMIT = sc.FINGER_TORQUE_LIMIT  # N m
SIGMA_SCALE = 10.0  # the critic's sigma / 10
NO_CONTACT_SCALE = 10.0  # no_contact / 10
AGE_SCALE = 600.0  # age / 600 (a training episode's length)
SIGMA_RESET = 10.0  # reset_memory's placeholder kernel width (the curriculum's widest); the caller sets it

# ------------------------------------------------------------------ layouts
MEM_DIMS = {
    "G_p": (3,),  # the object's world target
    "G_R": (3, 3),
    "C_p": (3,),  # the object's target in the wrist frame
    "C_R": (3, 3),
    "q_goal": (NJ,),  # the target finger joints
    "sigma": (),  # the kernel width
    "task": (NUM_TASKS,),  # one-hot
    "obj": (),  # index into the env's object list
    "anchor": (3,),  # the object's wrist-frame position when the current goal started
    "cmd": (NJ,),  # the finger command in force
    "a1": (NUM_ACTIONS,),  # the previous action, then the one before it
    "a2": (NUM_ACTIONS,),
    "contact": (NUM_CONTACTS,),  # the contacts reported with the current state
    "no_contact": (),  # control steps without contact
    "age": (),  # control steps in the episode
}
MEM_KEYS = tuple(MEM_DIMS)
MEM_DIM = sum(math.prod(s) for s in MEM_DIMS.values())
GOAL_FIELDS = ("G_p", "G_R", "C_p", "C_R", "q_goal", "sigma", "task", "obj", "anchor")  # advance() leaves these

SHAPE_DIM = 7
XI_DIM = len(CONTEXT_FIELDS) + SHAPE_DIM

OBS_SLICES = {"eG": (0, 6), "eC": (6, 12), "eH": (12, 18), "eq": (18, 38), "geo": (38, 98), "q": (98, 118),
              "pd": (118, 138), "gravity": (138, 141)}  # fmt: skip
OBS_DIM = 141
CRITIC_SLICES = {"obs": (0, 141), "contact": (141, 167), "xi": (167, 179), "object_vel": (179, 185),
                 "wrist_vel": (185, 191), "sigma": (191, 192), "task": (192, 207), "a1": (207, 233), "a2": (233, 259),
                 "no_contact": (259, 260), "age": (260, 261), "drop_dist": (261, 262)}  # fmt: skip
CRITIC_DIM = 262


def shape_features(p: ObjectParams) -> np.ndarray:
    """(7,): the object's length and width (m), its section one-hot (round, square, hex), taper and bulge."""
    return np.array([p.length, p.width, *(float(p.section == s) for s in SECTIONS), p.taper, p.bulge])


def flatten_memory(mem: dict) -> mx.array:
    """Memory dict -> (..., MEM_DIM), in MEM_KEYS order."""
    n = mem["age"].shape
    return mx.concatenate([mem[k].reshape(n + (math.prod(s),)) for k, s in MEM_DIMS.items()], -1)


def unflatten_memory(x: mx.array) -> dict:
    """(..., MEM_DIM) -> memory dict."""
    n, out, i = x.shape[:-1], {}, 0
    for k, s in MEM_DIMS.items():
        size = math.prod(s)
        out[k] = x[..., i : i + size].reshape(n + s)
        i += size
    return out


def reset_memory(n: int) -> dict:
    """n fresh memories: zeros, identity goal rotations and a placeholder width (finite errors and kernel); the caller
    sets each world's goal, width, task, object, anchor and command. Every key gets its own array, so writing one in
    place (MLX item assignment) leaves the others alone."""
    mem = {k: mx.zeros((n,) + s) for k, s in MEM_DIMS.items()}
    for k in ("G_R", "C_R"):
        mem[k] = mx.tile(mx.eye(3), (n, 1, 1))
    mem["sigma"] = mx.full((n,), SIGMA_RESET)
    return mem


def _col(v: mx.array) -> mx.array:
    return v[..., None]


class DexGoTask:
    """The DexGO task model on a DexGO MjModel (scene.build_model; DexGoEnv.model) and the env's object list."""

    dt = DT
    num_contacts = NUM_CONTACTS

    def __init__(self, model: mujoco.MjModel, objects: list[ObjectParams], n_points: int = NUM_POINTS,
                 wrist_pos_step: float = WRIST_POS_STEP):  # fmt: skip
        self.wrist_pos_step = wrist_pos_step  # m per control step at |a_p| = 1 (env.DexGoEnv's, ruling P3-p)
        palm = model.body(PALM_BODY).id
        if (model.body(int(model.body_parentid[palm])).name != "wrist" or np.abs(model.body_pos[palm]).max() > 0
                or np.abs(model.body_quat[palm] - [1, 0, 0, 0]).max() > 0):  # fmt: skip
            raise ValueError(f"{PALM_BODY} must sit at the wrist body's origin with identity rotation")
        self.objects = list(objects)
        self.kin = HandKinematics(model, PALM_BODY, list(sc.FINGER_JOINTS))
        self.link_idx = mx.array(np.array([self.kin.index(b) for b in LINK_BODIES], np.int32))
        self.link_ipos = mx.array(model.body_ipos[[model.body(b).id for b in LINK_BODIES]].astype(np.float32))
        acts = [model.actuator(f"{j}_actuator").id for j in sc.FINGER_JOINTS]
        lo, hi = model.actuator_ctrlrange[acts].T
        self.lo, self.hi = mx.array(lo.astype(np.float32)), mx.array(hi.astype(np.float32))
        pts = np.stack([surface_points(p, n_points, seed=0) for p in self.objects])
        self.points = mx.array(pts.astype(np.float32))  # (n_obj, n_points, 3), object frames
        mx.eval(self.link_idx, self.link_ipos, self.lo, self.hi, self.points)

    # these live at module level; the task exposes them as the other dex tasks do
    flatten_memory = staticmethod(flatten_memory)
    unflatten_memory = staticmethod(unflatten_memory)
    reset_memory = staticmethod(reset_memory)

    # -------------------------------------------------------------- kinematics
    def link_points(self, q: mx.array) -> mx.array:
        """(..., 20, 3): the 20 finger links' inertial centres in the wrist frame, LINK_BODIES' order."""
        fk = self.kin.forward(q)
        P = mx.take(fk.P, self.link_idx, axis=-2)
        Rb = mx.take(fk.R, self.link_idx, axis=-3)
        return P + mv3(Rb, self.link_ipos)

    def geometry(self, q: mx.array, pC: mx.array, RC: mx.array, points: mx.array) -> mx.array:
        """(..., 20, 3): from each link's inertial centre to its nearest surface point, in the wrist frame. pC, RC: the
        object's wrist-frame pose. points: its surface points in its own frame, each world's own, task.points[obj]
        (leading dims those of q or 1, e.g. (B, 1, n_points, 3) for windows (B, k)), or one object's (n_points, 3).
        The whole table task.points raises ValueError: with as many worlds as objects it has the per-world shape and
        would silently pair world i with object i. The nearest point is chosen without a gradient (in the object
        frame: argmin over i of |p_i|^2 - 2 l . p_i, l the link there); the gradient flows through the chosen point
        (pC, RC) and the link (q)."""
        L = self.link_points(q)
        lead = L.shape[:-2]
        self._check_points(points, lead)
        pts = mx.broadcast_to(points, lead + tuple(points.shape[-2:]))
        rel = mx.stop_gradient(mv3(T(RC)[..., None, :, :], L - pC[..., None, :]))  # the links in the object frame
        ps = mx.stop_gradient(pts)
        score = sum_last(ps * ps)[..., None, :] - 2 * mx.matmul(rel, mx.swapaxes(ps, -1, -2))
        idx = mx.argmin(score, -1)  # (..., 20)
        near = mx.take_along_axis(pts, idx[..., None], axis=-2)  # (..., 20, 3), object frame
        return pC[..., None, :] + mv3(RC[..., None, :, :], near) - L

    def _check_points(self, points: mx.array, lead: tuple) -> None:
        if points is self.points:
            raise ValueError("geometry takes each world's own points, task.points[obj], not the whole table")
        shape = tuple(points.shape)
        if len(shape) < 2 or shape[-1] != 3 or (len(shape) > 2 and (len(shape) != len(lead) + 2 or any(
                p not in (1, n) for p, n in zip(shape[:-2], lead)))):  # fmt: skip
            raise ValueError(f"points {shape}: expected one object's (n_points, 3) or each world's "
                             f"{tuple(lead) + ('n_points', 3)} (leading dims equal or 1)")  # fmt: skip

    # -------------------------------------------------------------- observations
    @staticmethod
    def goal_errors(x: mx.array, mem: dict) -> tuple[mx.array, ...]:
        """The raw goal errors (e^G_p, e^G_r, e^C_p, e^C_r, e^H_p, e^H_r), each (..., 3), in the wrist frame."""
        u = rw.unpack(x)
        pW, RW, pC, RC = u["pW"], u["RW"], u["pC"], u["RC"]
        RWt = T(RW)
        p_obj, R_obj = pW + mv3(RW, pC), mm3(RW, RC)
        H_p, H_R = rw.hand_target(mem)
        return (mv3(RWt, mem["G_p"] - p_obj), mv3(RWt, so3_log(mm3(mem["G_R"], T(R_obj)))),
                mem["C_p"] - pC, so3_log(mm3(mem["C_R"], T(RC))),
                mv3(RWt, H_p - pW), so3_log(mm3(RWt, H_R)))  # fmt: skip

    def actor_obs(self, x: mx.array, mem: dict, points: mx.array, key: mx.array | None = None,
                  geo: mx.array | None = None) -> mx.array:  # fmt: skip
        """The policy observation (..., 141), OBS_SLICES. points: each world's surface points, task.points[obj] (see
        geometry()); key: draws the U(+-0.02) finger noise on q before every slice derived from q, None: noise-free.
        geo: the clean geometry(q, pC, RC, points) of x when the caller has it (one kinematics pass per state serves
        the world model, the critic and the head); used only without a key, since the noisy joints move the links."""
        u = rw.unpack(x)
        q = u["q"]
        if key is not None:
            q = q + mx.random.uniform(-FINGER_NOISE, FINGER_NOISE, q.shape, key=key)
            geo = None
        if geo is None:
            geo = self.geometry(q, u["pC"], u["RC"], points)
        eGp, eGr, eCp, eCr, eHp, eHr = self.goal_errors(x, mem)
        gravity = -u["RW"][..., 2, :]  # R_W^T (0, 0, -1): minus R_W's third row
        enc, e = rw.encode, rw.ENC
        return mx.concatenate((enc(eGp, *e["G_p"]), enc(eGr, *e["G_r"]), enc(eCp, *e["C_p"]), enc(eCr, *e["C_r"]),
                               enc(eHp, *e["H_p"]), enc(eHr, *e["H_r"]), mem["q_goal"] - q,
                               enc(geo, *e["geo"]).reshape(q.shape[:-1] + (3 * len(LINK_BODIES),)), q, mem["cmd"] - q,
                               gravity), -1)  # fmt: skip

    def critic_obs(self, x: mx.array, mem: dict, xi: mx.array, points: mx.array,
                   geo: mx.array | None = None) -> mx.array:  # fmt: skip
        """The critic input (..., 262), CRITIC_SLICES: the noise-free actor_obs, the reported contacts, xi, the
        object's and the wrist's velocities in the wrist frame, sigma / 10, the task, a1, a2, no_contact / 10,
        age / 600 and the drop distance to [anchor, C*_p]. geo as actor_obs's."""
        u = rw.unpack(x)
        RWt = T(u["RW"])
        return mx.concatenate((self.actor_obs(x, mem, points, geo=geo), mem["contact"].astype(x.dtype), xi, u["vC"],
                               u["wC"], mv3(RWt, u["vW"]), mv3(RWt, u["wW"]), _col(mem["sigma"] / SIGMA_SCALE),
                               mem["task"], mem["a1"], mem["a2"], _col(mem["no_contact"] / NO_CONTACT_SCALE),
                               _col(mem["age"] / AGE_SCALE), _col(rw.seg_distance(u["pC"], mem["anchor"], mem["C_p"]))),
                              -1)  # fmt: skip

    @staticmethod
    def flatten_history(h: mx.array) -> mx.array:
        """The policy input is the single current observation."""
        return h

    # -------------------------------------------------------------- action and actuation
    def finger_command(self, cmd: mx.array, a_q: mx.array) -> mx.array:
        """The next finger command: clip(cmd + 0.0417 a_q, lo, hi), as DexGoEnv.step."""
        return mx.clip(cmd + FINGER_STEP * a_q, self.lo, self.hi)

    def executed(self, action: mx.array, cmd1: mx.array) -> mx.array:
        """(..., 26): what the step executes: the wrist increments (wrist_pos_step a_p m, 0.06 a_r rad, wrist frame)
        and the finger command cmd1."""
        return mx.concatenate((self.wrist_pos_step * action[..., :3], WRIST_ROT_STEP * action[..., 3:6], cmd1), -1)

    @staticmethod
    def pd_torque(x: mx.array, cmd1: mx.array, kp: mx.array, kd: mx.array) -> mx.array:
        """The finger position actuators' force (MuJoCo's law): clip(kp (cmd1 - q) - kd qd, -2, 2) N m, with each
        world's gains kp, kd (...,) (xi[..., 3], xi[..., 4])."""
        kp = kp if isinstance(kp, mx.array) else mx.array(kp)
        kd = kd if isinstance(kd, mx.array) else mx.array(kd)
        tau = _col(kp) * (cmd1 - x[..., :NJ]) - _col(kd) * x[..., NJ : 2 * NJ]
        return mx.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)

    # -------------------------------------------------------------- memory
    @staticmethod
    def advance(mem: dict, action: mx.array, cmd1: mx.array, contact: mx.array) -> dict:
        """The memory after a step with the action, its finger command cmd1 and the contacts reported with the
        post-step state (0/1 flags, bools or probabilities): cmd = cmd1, a2 = a1, a1 = action, contact, no_contact =
        (nc + 1) prod(1 - contact) (with flags: 0 after any contact, else nc + 1), age + 1. The goal fields
        (GOAL_FIELDS) are untouched. The result shares arrays with mem (the goal fields; its a2 is mem's a1) and with
        the arguments (cmd1, action): to change a key, give it a new array rather than writing into it in place (MLX
        item assignment changes the array every alias holds), or copy it first."""
        c = contact.astype(mem["no_contact"].dtype)
        out = dict(mem)
        out.update(cmd=cmd1, a2=mem["a1"], a1=action, contact=c,
                   no_contact=(mem["no_contact"] + 1) * mx.prod(1 - c, -1), age=mem["age"] + 1)  # fmt: skip
        return out
