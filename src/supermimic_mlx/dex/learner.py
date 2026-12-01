"""The learner of the hand SuperMimic variant (MLX): world-model + termination-head updates, the policy update through
imagined rollouts, and the critic's lambda-return fit.

Method as Dex-Supermimic documents it, implemented here from that description:
- World model: open-loop windows of the replay (8 steps); each step predicts the next physical state and contacts
  from the state, the startup simulator context, the disturbance cache and the executed joint target. Task state
  (goal, timers, cage counter, controller memory) is never an input: it is derived recursively from the predicted
  states by the analytic task model (supermimic_mlx.dex.mdp). Loss: normalized state error + 0.1 x contact BCE.
- Termination head: P(real termination) from the post-transition state and its task context, trained on replay
  terminations from both the true and the predicted states (importance-weighted for failure-focused sampling).
- Policy: imagined rollouts from replay starts through the frozen world model, analytic rewards, soft cage
  termination combined with the termination head, sampled pushes and goal switches; objective = survival-weighted
  discounted rewards + discounted terminal value. Critic: lambda returns on the imagined states.
All updates clip the global gradient norm to 1 (the actor also its values to 0.1).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..optim import MuonAdam, clip_grad_norm, clip_grad_value, flat, unflat
from ..rotations import T, mm3, mv3
from .kinematics import _cross
from .mdp import NJ, ReorientTask, difference, random_rotations, so3_exp, unpack
from .networks import Actor, Critic, FailureHead, WorldModel

MEM_SCALARS = ("hold", "goal_timer", "count", "in_window", "window_timer", "reward_window_timer", "reward_hold",
               "reward_hold_snapshot", "within", "cage", "age")  # fmt: skip
MEM_DIM = 9 + len(MEM_SCALARS) + 4 * NJ
AUX_DIM = 3 + 9 + 3 + 6 + 3 + 6  # palm_p, palm_R, pert_dir, pert_vel, env_origin, dr


def flatten_memory(mem: dict) -> mx.array:
    n = mem["c1"].shape[:-1]
    return mx.concatenate([mem["goal"].reshape(n + (9,))] + [mem[k][..., None] for k in MEM_SCALARS] + [mem["c1"], mem["c2"], mem["a1"], mem["a2"]], -1)


def unflatten_memory(x: mx.array) -> dict:
    n = x.shape[:-1]
    out = {"goal": x[..., :9].reshape(n + (3, 3))}
    for i, k in enumerate(MEM_SCALARS):
        out[k] = x[..., 9 + i]
    s = 9 + len(MEM_SCALARS)
    out["c1"], out["c2"], out["a1"], out["a2"] = (x[..., s + i * NJ : s + (i + 1) * NJ] for i in range(4))
    return out


def flatten_aux(aux: dict) -> mx.array:
    n = aux["palm_p"].shape[:-1]
    return mx.concatenate((aux["palm_p"], aux["palm_R"].reshape(n + (9,)), aux["pert_dir"], aux["pert_vel"], aux["env_origin"], aux["dr"]), -1)


def unflatten_aux(x: mx.array) -> dict:
    n = x.shape[:-1]
    return dict(palm_p=x[..., :3], palm_R=x[..., 3:12].reshape(n + (3, 3)), pert_dir=x[..., 12:15], pert_vel=x[..., 15:21],
                env_origin=x[..., 21:24], dr=x[..., 24:30])  # fmt: skip


def disturbance_of(aux: dict) -> mx.array:
    return mx.concatenate((aux["pert_dir"], aux["pert_vel"]), -1)


def gravity_in_palm(aux: dict) -> mx.array:
    """(..., 3): the unit gravity direction in the palm frame, palm_R^T (0, 0, -1) (palm_R: palm -> world)."""
    return -aux["palm_R"][..., 2, :]


def cube_rotations() -> np.ndarray:
    """(24, 3, 3): the cube's proper rotations, the signed permutation matrices of determinant 1."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3), np.float32)
            M[range(3), perm] = signs
            if np.linalg.det(M) > 0:
                out.append(M)
    return np.stack(out)


def relabel_cube(x: mx.array, S: mx.array) -> mx.array:
    """States (..., 58) with the cube's body axes relabeled by S (..., 3, 3): R -> R S. The cube's position and its
    palm-frame velocities do not change; its body-frame rotation increment turns by S^T."""
    R = x[..., 43:52].reshape(x.shape[:-1] + (3, 3))
    return mx.concatenate((x[..., :43], mm3(R, S).reshape(x.shape[:-1] + (9,)), x[..., 52:]), -1)


def hand_points(task) -> int:
    """How many hand points hand_in_cube gives: the cage bodies (palm, finger links 1-4) and the five fingertips."""
    return len(task.cage_idx) + len(task.tip_sites)


def hand_in_cube(task, x: mx.array, fk=None) -> mx.array:
    """(..., 3 hand_points): the cage bodies' origins and the fingertip sites relative to the cube's center, in the
    cube's body frame (rows R^T (P_i - p)). Contacts, which drive the cube's rotation, depend on where the hand is
    against the cube's faces; joint angles and the cube pose alone leave the hand's kinematics and this transform to
    the network. ``fk``: the state's hand kinematics when the caller has them."""
    fk = task.kin.forward(x[..., :20]) if fk is None else fk
    tips = mx.stack([task.kin.site(fk, s)[0] for s in task.tip_sites], -2)
    pts = mx.concatenate((fk.P[..., task.cage_idx, :], tips), -2)
    R = x[..., 43:52].reshape(x.shape[:-1] + (3, 3))
    return ((pts - x[..., None, 40:43]) @ R).reshape(x.shape[:-1] + (-1,))


def hand_vel_in_cube(task, x: mx.array, fk=None) -> mx.array:
    """(..., 3 hand_points): the time derivative of hand_in_cube, i.e. each hand point's velocity relative to the cube's
    material point under it, in the cube's body frame (rows R^T (V_i - v - w x (P_i - p)); v, w: the cube's palm-frame
    velocities). Contact friction depends on how a finger slides against a face. ``fk``: the state's hand kinematics
    with velocities (task.fk) when the caller has them."""
    fk = task.kin.forward(x[..., :20], x[..., 20:40]) if fk is None or fk.V is None else fk
    tips = [task.kin.site(fk, s)[0] for s in task.tip_sites]
    pts = mx.concatenate((fk.P[..., task.cage_idx, :], mx.stack(tips, -2)), -2)
    vel = mx.concatenate((fk.V[..., task.cage_idx, :], mx.stack([task.kin.site_velocity(fk, s) for s in task.tip_sites], -2)), -2)
    r = pts - x[..., None, 40:43]
    rel = vel - x[..., None, 52:55] - _cross(mx.broadcast_to(x[..., None, 55:58], r.shape), r)
    R = x[..., 43:52].reshape(x.shape[:-1] + (3, 3))
    return (rel @ R).reshape(x.shape[:-1] + (-1,))


def box_sdf(local: mx.array, half: mx.array) -> mx.array:
    """(...,): signed distances of points (..., 3) in a box's frame to the box of half-sizes ``half`` (negative inside;
    the square root sees a clamped argument, so inside points, where it is not taken, get finite gradients)."""
    q = mx.abs(local) - half
    d2 = (mx.maximum(q, 0.0) ** 2).sum(-1)
    return mx.where(d2 > 0, mx.sqrt(mx.maximum(d2, 1e-20)), 0.0) + mx.minimum(q.max(-1), 0.0)


def advance_disturbance(aux: dict, push: mx.array) -> dict:
    """A recorded or sampled push (a change of the cube's palm-frame linear velocity) updates the world-frame
    disturbance cache (pert_dir, pert_vel), as the simulator's interval event does."""
    dv = mv3(aux["palm_R"], push[..., 52:55])
    event = (mx.abs(dv).sum(-1, keepdims=True) > 0)
    direction = dv / mx.maximum(mx.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
    out = dict(aux)
    out["pert_dir"] = mx.where(event, direction, aux["pert_dir"])
    out["pert_vel"] = mx.where(event, mx.concatenate((dv, mx.zeros_like(dv)), -1), aux["pert_vel"])
    return out


@dataclass
class LearnerCfg:
    wm_hidden: tuple = (2048, 2048, 2048)
    critic_hidden: tuple = (512, 512, 256, 128)  # upstream HEAD; the released checkpoints: (512, 256, 128)
    wm_window: int = 8
    wm_batch: int = 2048
    contact_weight: float = 0.1
    pi_batch: int = 1024
    horizon: int = 32
    gamma: float = 0.99
    lam: float = 0.95
    # the actor's objective: 1 = the horizon's discounted return + gamma^H V (upstream); < 1: the lambda-return of the
    # critic's targets, so the gradient also flows through V at every imagined step and long chains weigh (gamma lam)^t
    pi_lam: float = 1.0
    critic_epochs: int = 5
    critic_minibatches: int = 4
    # rows per critic minibatch; 0: horizon x pi_batch / critic_minibatches (upstream). Fewer rows: each epoch's
    # minibatches cover a fresh random subset (the step count and minibatch size of a smaller policy batch)
    critic_rows: int = 0
    lr: float = 2e-4
    wm_lr_mult: float = 1.0
    pi_lr_mult: float = 1.0
    critic_lr_mult: float = 1.0
    failure_clip: float = 0.1
    # the termination head's "true" training branch: the recorded x1 with the step's RECORDED (pre-step) memory and
    # auxiliary state (Dex-Supermimic, first commit and HEAD), or with the NEXT memory recursed on x1 ("next": the
    # variant of the first MacMimic runs); its normalizer always uses the next memory (upstream's `fixed` variant)
    head_true_memory: str = "recorded"
    pi_opt: str = "adam"
    pi_beta1: float = 0.9
    pi_muon_scale: float = 0.2  # with pi_opt muon: the hidden matrices' update RMS per unit step size
    pi_beta2: float = 0.95  # Dex-Supermimic's actor: AdamW(betas=(0.9, 0.95), weight_decay=0); the other modules: Adam defaults
    wm_opt: str = "adam"
    # the world model also gets gravity in the palm frame: the mount's pitch is drawn per episode and palm-frame states
    # alone do not show it (Dex-Supermimic: off; the critic's and the head's contexts carry the palm orientation)
    wm_gravity: bool = False
    # the world model also gets the hand's points in the cube's body frame (hand_in_cube; Dex-Supermimic: off)
    wm_hand_geom: bool = False
    # with wm_hand_geom: the window's later steps reuse the termination head's kinematics of the previous predicted
    # state (stop-gradient; a push changes only the cube's velocities) instead of their own pass with gradients
    wm_geom_reuse_fk: bool = False
    # the world model also gets each hand point's signed distance to the cube's box (box_sdf; needs wm_hand_geom)
    wm_hand_sdf: bool = False
    # the world model also gets each hand point's velocity relative to the cube in its frame (hand_vel_in_cube; needs
    # wm_hand_geom)
    wm_hand_vel: bool = False
    wm_kin_prior: bool = False  # integrated channels = kinematic integral of the predicted velocities + a residual
    # with wm_hand_geom: world-model training sees the hand geometry of its predicted states without a gradient through
    # the kinematics (the state itself still carries one); imagination keeps the full gradient
    wm_geom_sg: bool = False
    wm_wd: float = 0.0  # with wm_opt muon: decoupled weight decay of the world model's hidden matrices (0: none, upstream)
    soft_task: bool = True  # imagination's differentiable goal / cage logic (Dex-Supermimic); False: the simulator's hard logic
    push_prob_period_s: float = 1.2  # an imagined push happens with probability dt / 1.2 per step
    push_warmup_s: float = 3.0
    push_min_speed: float = 0.05
    push_speed_range: float = 0.1
    # imagination's stochastic parts (upstream: both on); off only for gradient-variance studies and their A/B
    imag_obs_noise: bool = True  # the policy observation's corruption (joint noise, cube outliers)
    imag_push: bool = True  # sampled interval pushes on the cube
    imag_obs_outliers: bool = True  # with imag_obs_noise: the 2 % cube position / orientation outliers too
    # > 0: in the policy update's backward pass, each start's gradient at its action is clipped per step to this many
    # times the batch median (row norms): per-start actor gradients are heavy-tailed (a few chaotic imagined
    # trajectories carry most of a batch's gradient); 0: off (upstream)
    act_grad_clip: float = 0.0
    # > 0: this fraction of the imagined starts gets a new goal within imag_goal_max rad of the cube's orientation
    # (relabel_goals; the world model never sees the goal, so only imagination's start distribution changes)
    imag_goal_frac: float = 0.0
    imag_goal_max: float = 1.0
    # pen (PenLearner) only: imagination's joint-velocity noise 0.25 qd + U(+-0.05), 4x the simulator's U(+-0.0125)
    # (Dex-Supermimic's discrepancy, reproduced by the pen_dexsupermimic preset); off: the simulator's noise
    imag_vel_noise_4x: bool = False


GOAL_TIMERS = ("hold", "goal_timer", "in_window", "window_timer", "reward_window_timer", "reward_hold", "reward_hold_snapshot", "within")


def relabel_goals(task: ReorientTask, x, mem: dict, hist, frac: float, max_angle: float, key):
    """A fraction frac of the starts get a goal at a uniform angle in [0, max_angle] about a random axis from the cube's
    orientation, their success timers cleared (the episode's goal count kept). The observation history's cube-to-goal
    error (rows 1-2 of tag^T R G^T tag) becomes rows @ tag^T G_old G_new^T tag: exact for every history frame whose
    goal is the current one, and the noise of the recorded frames is kept."""
    B = x.shape[0]
    k = mx.random.split(key, 3)
    sel = mx.random.uniform(shape=(B,), key=k[0]) < frac
    d = mx.random.normal((B, 3), key=k[1])
    d = d / mx.linalg.norm(d, axis=-1, keepdims=True)
    th = mx.random.uniform(shape=(B, 1), key=k[2]) * max_angle
    goal = mx.where(sel[:, None, None], mm3(unpack(x)[3], so3_exp(d * th)), mem["goal"])
    tag = task.tag_R_palm
    M = mm3(mm3(T(tag), mm3(mem["goal"], T(goal))), tag)
    rows = hist[..., 43:49].reshape(hist.shape[:-1] + (2, 3))
    ori = mm3(rows, M[:, None]).reshape(hist.shape[:-1] + (6,))
    hist = mx.where(sel[:, None, None], mx.concatenate((hist[..., :43], ori, hist[..., 49:]), -1), hist)
    out = dict(mem)
    out["goal"] = goal
    for name in GOAL_TIMERS:
        out[name] = mx.where(sel, 0.0, mem[name])
    return out, hist


def row_grad_clip(k: float):
    """Identity whose backward pass clips each row of the cotangent to k x the median row norm of the batch."""

    @mx.custom_function
    def f(a):
        return a

    @f.vjp
    def f_vjp(primals, cotangent, output):
        n = mx.sqrt((cotangent * cotangent).sum(-1, keepdims=True) + 1e-20)
        tau = k * mx.sort(n.reshape(-1))[n.shape[0] // 2]
        return cotangent * mx.minimum(1.0, tau / n)

    return f


class Learner:
    def __init__(self, task: ReorientTask, xi_dim: int, cfg: LearnerCfg, seed: int = 0):
        self.task, self.cfg, self.xi_dim = task, cfg, xi_dim
        mx.random.seed(seed)
        self._networks()
        mk = lambda mod, kind, b2=0.999, b1=0.9, ms=0.2, wd=0.0: MuonAdam(flat(mod.trainable_parameters()), mod.net.hidden_weight_paths("net") if kind == "muon" else (),  # noqa: E731
                                                                          betas=(b1, b2), muon_scale=ms, weight_decay=wd)
        self.opt_pi = mk(self.actor, cfg.pi_opt, cfg.pi_beta2, cfg.pi_beta1, cfg.pi_muon_scale)
        self.opt_wm = mk(self.wm, cfg.wm_opt, wd=cfg.wm_wd)
        self.opt_fail, self.opt_v = mk(self.fail, "adam"), mk(self.critic, "adam")
        # the termination head's switch in imagination (training sets it after the failure warm-up). It must be one of
        # the compiled updates' inputs: mx.compile freezes any other array it reads at its first trace (until
        # 2026-11-24 the switch sat outside them, so every compiled run imagined without the head)
        self._flags = {"use_fail": mx.array(0.0)}
        self.freeze_head = False  # --freeze_head (diagnostic): no head training, no head-normalizer updates; read at trace time
        self.state = [self.actor.state, self.wm.state, self.fail.state, self.critic.state, self.opt_pi.state, self.opt_wm.state,
                      self.opt_fail.state, self.opt_v.state, self._flags]  # fmt: skip
        self._act_clip = row_grad_clip(cfg.act_grad_clip) if cfg.act_grad_clip > 0 else None
        self._wm_c = mx.compile(self._wm_update, inputs=self.state, outputs=self.state)
        self._wm_c_nohead = mx.compile(lambda w, lr: self._wm_update(w, lr, head=False), inputs=self.state, outputs=self.state)
        self._pi_c = mx.compile(self._pi_update, inputs=self.state, outputs=self.state)
        self._v_c = mx.compile(self._v_update, inputs=self.state, outputs=self.state)
        self._act_c = mx.compile(self._act, inputs=self.state, outputs=self.state)

    def _networks(self) -> None:
        """The actor, world model, termination head and critic, in this order (they draw their initial weights from
        the seeded generator); another task's learner overrides their sizes."""
        task, cfg, xi_dim = self.task, self.cfg, self.xi_dim
        self.context_dim = task.frame_dim + xi_dim
        self.wm_in = 58 + xi_dim + 9 + NJ + (3 if cfg.wm_gravity else 0) + (3 * hand_points(task) if cfg.wm_hand_geom else 0) + (hand_points(task) if cfg.wm_hand_sdf else 0) + (3 * hand_points(task) if cfg.wm_hand_vel else 0)
        self.actor = Actor(207, NJ)
        self.wm = WorldModel(self.wm_in, task.num_contacts, cfg.wm_hidden, (task.dt, task.substeps) if cfg.wm_kin_prior else None)
        self.fail = FailureHead(self.context_dim)
        self.critic = Critic(self.context_dim, cfg.critic_hidden)

    # ------------------------------------------------------------------ shared pieces
    def wm_inputs(self, x, xi, aux, u, fk=None, geom_sg=False):
        parts = [x, xi, disturbance_of(aux)]
        if self.cfg.wm_gravity:
            parts.append(gravity_in_palm(aux))
        if self.cfg.wm_hand_geom:
            xg = mx.stop_gradient(x) if geom_sg else x  # (a given fk then has to be gradient-free too)
            if self.cfg.wm_hand_vel and (fk is None or fk.V is None):  # one pass with velocities serves both
                fk = self.task.kin.forward(xg[..., :20], xg[..., 20:40])
            parts.append(hand_in_cube(self.task, xg, fk))
            if self.cfg.wm_hand_sdf:
                parts.append(box_sdf(parts[-1].reshape(x.shape[:-1] + (-1, 3)), self.task.cube_half))
            if self.cfg.wm_hand_vel:
                parts.append(hand_vel_in_cube(self.task, xg, fk))
        return mx.concatenate(parts + [u], -1)

    def context(self, x, mem, aux, xi, fk=None):
        return mx.concatenate((self.task.task_frame(x, mem, aux, fk), xi), -1)

    def gains(self, xi):
        """Kp and Kd ratios of the simulator context (its last 40 values: 20 Kp ratios, then 20 Kd ratios)."""
        return xi[..., -40:-20], xi[..., -20:]

    @property
    def use_fail(self) -> mx.array:
        return self._flags["use_fail"]

    @use_fail.setter
    def use_fail(self, value) -> None:
        # from a Python float: a concrete array, no lazy op on this thread's stream (--overlap's learner thread has its own)
        self._flags["use_fail"] = mx.array(float(value), mx.float32)

    def _act(self, obs):
        return self.actor(obs)

    def act(self, obs: mx.array) -> mx.array:
        return self._act_c(obs)

    def step_task(self, x, x1, mem, aux, action, target, contact, tau, next_goal):
        """Analytic reward, cage and memory recursion of one step (mjlab's order)."""
        r, cage = self.task.reward(x1, mem, aux, action, contact, tau)
        d = self.task.soft_terminated(mem)
        nxt = self.task.advance_controller(mem, action, target)
        nxt["cage"] = cage
        return r, d, nxt, next_goal

    # ------------------------------------------------------------------ world model + termination head
    def _true_step(self, x1, mem, aux, action, target, contact, xi):
        """The termination head's input on a recorded transition and the next memory: the controller, cage and command
        recursion (hard logic, the episode's goal) on the recorded post-physics state x1."""
        task = self.task
        fk = task.kin.forward(x1[..., :20])  # positions only: the cage counter and the context need no velocities
        cage = task.cage_counter(x1, mem, fk.P)
        nxt = task.advance_controller(mem, action, target)
        nxt["cage"] = cage
        nxt = task.command_update(unpack(x1)[3], nxt, nxt["goal"])
        return mx.concatenate((x1, self.context(x1, nxt, aux, xi, fk)), -1), nxt

    def true_features(self, x1, m, aux, action, target, contact, xi):
        """_true_step's head input for flat recorded memory and auxiliary data."""
        return self._true_step(x1, unflatten_memory(m), unflatten_aux(aux), action, target, contact, xi)[0]

    def update_norms(self, x, x1, u, m, aux, action, target, contact, xi, ok=None):
        """The world model's and the termination head's normalizers from real transitions as they are collected
        (Dex-Supermimic's `fixed` variant, the released checkpoints' config): the caller passes the training worlds'
        rows only; ``ok`` (0-dim bool) skips the batch."""
        self.wm.norm.update(self.wm_inputs(x, xi, unflatten_aux(aux), u), ok)
        self.wm.delta_norm.update(difference(x, x1), ok)
        if not self.freeze_head:
            self.fail.norm.update(self.true_features(x1, m, aux, action, target, contact, xi), ok)

    def _wm_loss(self, w, lr_unused):
        c, task = self.cfg, self.task
        x, mem, aux, xi = w["x"][:, 0], unflatten_memory(w["m"][:, 0]), unflatten_aux(w["aux"][:, 0]), w["xi"]
        mem_t = mem
        std = self.wm.error_std()
        S = w.get("sym")  # --wm_cube_sym: per window, a cube rotation relabeling its body axes (R -> R S)
        if S is not None:
            x = relabel_cube(x, S)
        losses, pred_feat, true_feat = [], [], []
        fk_in = None  # --wm_geom_reuse_fk: the input state's hand kinematics from the previous step's head features
        for j in range(c.wm_window):
            u, act, tgt, push = w["u"][:, j], w["action"][:, j], w["c"][:, j], w["push"][:, j]
            x1, logit = self.wm(x, self.wm_inputs(x, xi, aux, u, fk_in, c.wm_geom_sg))
            target = w["x1"][:, j] if S is None else relabel_cube(w["x1"][:, j], S)
            e = ((difference(x1, target) / std) ** 2).mean(-1)
            bce = (mx.logaddexp(0.0, logit) - logit * w["contact"][:, j]).sum(-1)
            losses.append(e + c.contact_weight * bce)
            xs1 = mx.stop_gradient(x1)
            if S is not None:  # the termination head's features in the episode's own labeling (goals name faces)
                xs1 = relabel_cube(xs1, T(S))
            fk1 = task.kin.forward(xs1[..., :20])  # positions only: the cage counter and the context need no velocities
            cage = task.cage_counter(xs1, mem, fk1.P, soft=c.soft_task)
            nxt = task.advance_controller(mem, act, tgt)
            nxt["cage"] = cage
            mem = task.command_update(unpack(xs1)[3], nxt, nxt["goal"], soft=c.soft_task)  # supervised replay keeps the goal
            pred_feat.append(mx.concatenate((xs1, self.context(xs1, mem, aux, xi, fk1)), -1))
            if c.wm_geom_reuse_fk:
                fk_in = fk1
            if c.head_true_memory == "next":  # the same recursion on the recorded post-physics states
                feat, mem_t = self._true_step(w["x1"][:, j], mem_t, aux, act, tgt, w["contact"][:, j], xi)
            else:  # upstream: the recorded state x1 under the step's recorded memory and auxiliary state
                x1r = w["x1"][:, j]
                feat = mx.concatenate((x1r, self.context(x1r, unflatten_memory(w["m"][:, j]), unflatten_aux(w["aux"][:, j]), xi)), -1)
            true_feat.append(feat)
            aux = advance_disturbance(aux, push)
            x = x1 + push
        mask = w["mask"]
        wm_loss = (mx.stack(losses, 1) * mask).sum() / mask.shape[0]
        return wm_loss, (mx.stack(pred_feat, 1), mx.stack(true_feat, 1))

    def _fail_loss(self, pred, true, label, mask, imp):
        bce = lambda z: mx.logaddexp(0.0, z) - z * label  # noqa: E731
        lt, lp = self.fail(true), self.fail(pred)
        denom = mx.maximum(mask.sum(), 1.0)
        return ((bce(lt) + bce(lp)) * mask * imp).sum() / (2 * denom)

    def _wm_update(self, w, lr, head=True):
        (loss, (pred, true)), g = nn.value_and_grad(self.wm, self._wm_loss)(w, lr)
        g, _ = clip_grad_norm(flat(g), 1.0)
        self.wm.update(unflat(self.opt_wm.step(flat(self.wm.trainable_parameters()), g, lr * self.cfg.wm_lr_mult)))
        if not head:  # --head_every: the termination head skips this batch (its features are then never computed)
            return loss / self.cfg.wm_window, mx.array(float("nan"))
        pred, true = mx.stop_gradient(pred), mx.stop_gradient(true)
        fl, gf = nn.value_and_grad(self.fail, self._fail_loss)(pred, true, w["terminated"], w["mask"], w["importance"])
        gf, _ = clip_grad_norm(flat(gf), 1.0)
        self.fail.update(unflat(self.opt_fail.step(flat(self.fail.trainable_parameters()), gf, lr)))
        return loss / self.cfg.wm_window, fl

    def wm_update(self, w: dict, lr: float, head: bool = True):
        return (self._wm_c if head and not self.freeze_head else self._wm_c_nohead)(w, mx.array(lr))

    def wm_holdout_loss(self, w: dict):
        return self._wm_loss(w, None)[0] / self.cfg.wm_window

    # ------------------------------------------------------------------ policy and critic
    def _rollout(self, w, push_scale, key):
        c, task = self.cfg, self.task
        x, mem, aux, xi = w["x"], unflatten_memory(w["m"]), unflatten_aux(w["aux"]), w["xi"]
        hist = w["hist"]  # (B, 3, 69) oldest first
        bias = w["bias"]
        if c.imag_goal_frac > 0:  # its own key: imagination's other draws stay those of the run without it
            mem, hist = relabel_goals(task, x, mem, hist, c.imag_goal_frac, c.imag_goal_max, mx.random.split(key, 2)[1])
        kp_r, kd_r = self.gains(xi)
        B = x.shape[0]
        keys = mx.random.split(key, c.horizon * 5)
        survival, objective = mx.ones((B,)), mx.zeros((B,))
        ctxs, rs, conts = [], [], []
        r_g, c_g = [], []  # with gradients, for the lambda objective
        fk = task.fk(x)  # a push changes only the cube's velocity: the next state's hand kinematics are x1's
        for t in range(c.horizon):
            ctxs.append(self.context(x, mem, aux, xi, fk))
            a = self.actor(task.flatten_history(hist))
            if self._act_clip is not None:
                a = self._act_clip(a)
            target = task.controller(a, mem["c1"], mem["age"])
            u = target - bias
            x1, logit = self.wm(x, self.wm_inputs(x, xi, aux, u, fk))
            tau = task.pd_torque(x, u, kp_r, kd_r)
            fk = task.fk(x1)
            r, cage = task.reward(x1, mem, aux, a, mx.sigmoid(logit), tau, fk=fk, target=target, soft=c.soft_task)
            d = task.soft_terminated(mem)
            nxt = task.advance_controller(mem, a, target)
            nxt["cage"] = cage
            goal = mm3(task.tag_R_palm, random_rotations(B, keys[5 * t]))  # palm-frame goal, uniform in the tag frame
            nxt = task.command_update(unpack(x1)[3], nxt, goal, soft=c.soft_task)
            p_fail = mx.minimum(mx.sigmoid(self.fail(mx.concatenate((x1, self.context(x1, nxt, aux, xi, fk)), -1))), c.failure_clip)
            d = 1 - (1 - d) * (1 - p_fail * self.use_fail)
            objective = objective + (c.gamma**t) * survival * r
            survival = survival * (1 - d)
            r_g.append(r), c_g.append(1 - d)
            rs.append(mx.stop_gradient(r)), conts.append(mx.stop_gradient(1 - d))
            # sampled interval push on the cube (a palm-frame velocity change), after the push warm-up
            speed = c.push_min_speed + mx.random.uniform(shape=(B, 1), key=keys[5 * t + 1]) * c.push_speed_range * push_scale
            dirn = mx.random.normal((B, 3), key=keys[5 * t + 2])
            dv = dirn / mx.linalg.norm(dirn, axis=-1, keepdims=True) * speed
            event = (mx.random.uniform(shape=(B, 1), key=keys[5 * t + 3]) < task.dt / c.push_prob_period_s) & (nxt["age"][:, None] * task.dt >= c.push_warmup_s)
            if not c.imag_push:
                event = mx.zeros_like(event)
            push = mx.concatenate((mx.zeros((B, 52)), dv * event, mx.zeros((B, 3))), -1)
            aux = advance_disturbance(aux, push)
            x, mem = x1 + push, nxt
            o = task.observation(x, mem, aux)
            o = task.noisy_observation(o, keys[5 * t + 4], c.imag_obs_outliers) if c.imag_obs_noise else o
            hist = mx.concatenate((hist[:, 1:], o[:, None]), 1)
        final = self.context(x, mem, aux, xi, fk)
        ctxs.append(final)
        if c.pi_lam < 1.0:
            objective = lambda_return(r_g, c_g, self.critic(mx.stack(ctxs[1:])), c.gamma, c.pi_lam)
        else:
            objective = objective + (c.gamma**c.horizon) * survival * self.critic(final)
        return -objective.mean(), (mx.stack(ctxs), mx.stack(rs), mx.stack(conts), survival.mean())

    def _pi_update(self, w, lr, push_scale, key):
        (loss, aux), g = nn.value_and_grad(self.actor, self._rollout)(w, push_scale, key)
        g, gn = clip_grad_norm(flat(g), 1.0)
        g = clip_grad_value(g, 0.1)
        ok = mx.isfinite(gn)
        self.actor.update(unflat(self.opt_pi.step(flat(self.actor.trainable_parameters()), g, lr * self.cfg.pi_lr_mult, ok=ok)))
        ctxs, rs, conts, surv = (mx.stop_gradient(v) for v in aux[:4])  # a task's rollout may add diagnostics after them
        self.critic.norm.update(ctxs.reshape(-1, ctxs.shape[-1]))
        values = self.critic(ctxs)
        ret = values[-1]
        targets = []
        for t in reversed(range(self.cfg.horizon)):
            ret = rs[t] + self.cfg.gamma * conts[t] * ((1 - self.cfg.lam) * values[t + 1] + self.cfg.lam * ret)
            targets.append(ret)
        targets = mx.stack(targets[::-1])
        return (loss, surv, ctxs[:-1].reshape(-1, ctxs.shape[-1]), targets.reshape(-1),
                *self._pi_diagnostics(aux[4:], gn, values))  # fmt: skip

    def _pi_diagnostics(self, extra: tuple, grad_norm: mx.array, values: mx.array) -> tuple:
        """A task's diagnostics of one policy update, extra outputs of the compiled update (policy_update returns them
        after its three): from the rollout's outputs after its four (``extra``), the actor's pre-clip gradient norm and
        the critic's values of the imagined states (H + 1, B), after its normalizer took this batch. None here (the
        reorient and pen tasks: their compiled update is unchanged); DexGoLearner's."""
        return ()

    def _v_loss(self, f, y):
        return ((self.critic(f) - y) ** 2).mean()

    def _v_update(self, f, y, lr):
        loss, g = nn.value_and_grad(self.critic, self._v_loss)(f, y)
        g, _ = clip_grad_norm(flat(g), 1.0)
        self.critic.update(unflat(self.opt_v.step(flat(self.critic.trainable_parameters()), g, lr * self.cfg.critic_lr_mult)))
        return loss

    def policy_update(self, w: dict, lr: float, push_scale: float, rng: np.random.Generator, pi_scale: float = 1.0,
                      critic_epochs: int | None = None):
        """One actor update and the critic's fit; ``pi_scale`` scales the actor's step size only (a schedule);
        ``critic_epochs`` overrides the config's (a schedule). Returns (actor loss, critic loss, imagined survival)
        and then the task's diagnostics of the update, if it has any (_pi_diagnostics; DexGO: one dict)."""
        loss, surv, feats, targets, *diag = self._pi_c(w, mx.array(lr * pi_scale), mx.array(push_scale), mx.random.key(int(rng.integers(2**31))))
        # start the GPU on each piece while Python builds the next: one big graph evaluated at the end leaves the GPU
        # idle while MLX replays the compiled graphs and walks them (~30 ms per iteration); the same operations
        mx.async_eval(loss, surv, feats, targets, *diag, self.state)
        n = feats.shape[0]
        mb = self.cfg.critic_rows or n // self.cfg.critic_minibatches
        assert mb * self.cfg.critic_minibatches <= n, f"critic_rows {mb} x {self.cfg.critic_minibatches} minibatches > {n} rows"
        v_loss = mx.array(0.0)
        for _ in range(self.cfg.critic_epochs if critic_epochs is None else critic_epochs):
            perm = mx.array(rng.permutation(n).astype(np.int32))
            for i in range(self.cfg.critic_minibatches):
                ids = perm[i * mb : (i + 1) * mb]
                v_loss = self._v_c(feats[ids], targets[ids], mx.array(lr))
            mx.async_eval(v_loss, self.state)
        return (loss, v_loss, surv, *diag)


def lambda_return(rs, conts, values, gamma: float, lam: float):
    """G_0 of G_t = r_t + gamma c_t ((1 - lam) V_{t+1} + lam G_{t+1}), G_H = V_H: rs, conts lists of H (B,) arrays,
    values (H, B) = V(s_1) .. V(s_H) (the critic's training targets use the same recursion)."""
    ret = values[-1]
    for t in reversed(range(len(rs))):
        ret = rs[t] + gamma * conts[t] * ((1 - lam) * values[t] + lam * ret)
    return ret


def cosine_lr(it: int, lr: float, decay_iters: int, final_ratio: float) -> float:
    p = min(it / decay_iters, 1.0)
    return lr * (final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * p)))
