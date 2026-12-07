# SPDX-License-Identifier: Apache-2.0
"""DexGO's world-model learner (the task of arXiv 2611.36195, implemented from the paper's description; DexGO has
released no code): MacMimic's method (supermimic_mlx.dex.learner.Learner: its optimizers, compiled updates,
termination-head switch and critic fit) on DexGO's task model (supermimic_mlx.dex.dexgo.task and reward), following the
pen's subclass (supermimic_mlx.dex.pen.learner). A world model learns the hand-object dynamics from the replay; the
actor is trained by backpropagating DexGO's differentiable reward through imagined rollouts, a critic bootstraps
beyond the horizon and a termination head models drops.

Networks: the actor 141 -> 26 (task.actor_obs -> the action); the world model 168 -> the 64-value state change
(reward.DELTA_DIM, integrated by reward.integrate: the wrist's part in its pre-step frame) and the 26 contact logits; the
critic on task.critic_obs (262); the termination head on the post-transition state's invariant part and its critic_obs
(68 + 262 = 330, HEAD_SLICES; ruling T7-a): the state's joints and wrist-frame object channels (x[:58]), the wrist's
velocities and gravity in the wrist frame, and the wrist's height above the floor (z = 0), which a turn about world z
or a horizontal shift leaves unchanged.

World-model inputs (WM_SLICES; plan Call 4: invariant to the wrist's world pose, no world position or yaw):
    0:40     q, qd
    40:58    the object's pose and velocities in the wrist frame (pC, RC, vC, wC: the state's own channels)
    58:64    the wrist's linear and angular velocity in the wrist frame
    64:67    gravity in the wrist frame, R_W^T (0, 0, -1)
    67:79    xi (the context in force: the world's physics and its object's shape features)
    79:82    the force pulse acting during the step, in the pre-step wrist frame (the replay's `pulse`)
    82:142   the local geometry in raw metres (task.geometry: each finger link's inertial centre to its nearest surface
             point; 123 objects share one model)
    142:168  u, the executed action (task.executed: the wrist increments in the wrist frame, the finger command)
The world-frame state (the wrist's pose and velocities) and memory fields (G_p, G_R) never reach a network: the world
model gets the inputs above, the critic critic_obs (plan Call 3), the termination head the invariant state and
critic_obs, the actor actor_obs.

World-model windows (B, k), from DexGoTaskEnv's record: x, x1, u, action, m, contact, terminated, pulse, xi. A
window can cross an episode end; the replay's mask zeros its steps after the end (and after an invalid record), so the
window's xi and object, its first step's, are right on every step that counts. Steps chain x <- x1 (no state kicks: the
pulse is an input). The termination head's predicted features at step j: the stop-gradient predicted x1 with the
memory advanced from the step's recorded memory m_j by its action, its finger command and the predicted contact
probabilities. The memory restarts from each step's record: every field but the no-contact counter is then the
recorded one, and goal switches (a reached goal chained into the next, which nothing predicts) come from the records
(my call). The true branch: the recorded x1 with m_j advanced by the recorded contacts, the environment's next memory
(ruling T7-b: DexGO always uses head_true_memory "next", also the head normalizer's input, update_norms; the recorded
pre-step memory does not describe x1: its contacts, previous actions, command and age are a step behind).

Masked steps contribute exactly 0 with finite gradients: their recorded x1 (non-finite when the world broke) is
replaced by the stop-gradient prediction, and a window whose first record is invalid starts from a finite placeholder
state. The update skips the world model's and the head's optimizer steps whose gradient is not finite (as the policy
update does), so no record can write NaN into the networks.

Imagination (plan Call 7), per step, in the environment's order (sim.DexGoTaskEnv.step), from starts whose memory
takes the curriculum's current kernel width of its task (`widths`, ruling I2: the replay's memory holds the width when
its goal started, up to a replay's span of levels ago); the critic's input, the reward and the head see that width:

    the critic's input critic_obs(x, memory)
    a = actor(observation)
    cmd1 = finger_command(memory cmd, a_q); u = executed(a, cmd1)
    pulse: with probability 0.25 per world, N(0, (2 N/kg x mass)^2) per axis, the simulator's distribution (isotropic,
           so drawn in the wrist frame directly); imag_push False: none
    x1, contact logits = world model(x, inputs(x, xi, pulse, u)); p = sigmoid(logits)
    tau = pd_torque(x1, cmd1, kp, kd), the world's gains from xi, at the post-step state (ruling I1: the simulator's
          finger_tau is the actuator force of the control step's last physics substep, one substep before x1; the
          pre-step state's differs from it by ~5x more)
    d_rule = soft_drop(x1, memory, p)
    memory' = advance(memory, a, cmd1, p)
    d = 1 - (1 - d_rule)(1 - min(P_head(head_state(x1), critic_obs(x1, memory')), failure_clip) x use_fail)
    r = reward(x1, memory, a, p, tau, d, goal_kernel_wide, torque_weight, drop_penalty): a drop costs drop_penalty
          (-30, the paper's) x the step's termination probability
          (goal_kernel_wide: the simulator's wide goal kernel W, 0 = the paper's kernel alone; ruling P3-h;
          torque_weight: the simulator's torque term's weight, the paper's 0.01; ruling P3-t;
          drop_penalty: the simulator's drop reward, <= 0; ruling P3-u)
    observation = actor_obs(x1, memory', the U(+-0.02 rad) finger noise if imag_obs_noise)

Each start keeps its goal for the whole horizon (advance leaves the goal fields); rewards are per control step. Each
start's object's surface points (task.points[obj]) are gathered once per batch, and one clean local-geometry pass per
state serves the world model's inputs, the critic and the head (the noisy observation takes its own: the noise moves
the links). The trainer sets `use_fail` and `widths` (the curriculum's per-task widths, Curriculum.widths) before a
policy update (compiled inputs, as in the base class; `widths` starts at the curriculum's first, WIDTHS[0]).
goal_kernel_wide is fixed at construction (a constant of the compiled updates), the environment's (--goal_kernel_wide);
so are torque_weight (--torque_weight) and drop_penalty (--drop_penalty).

Diagnostics (ruling P3-i; no change to the update): the compiled policy update also returns PI_DIAGNOSTICS, from the
forward pass it already makes: the actor's pre-clip gradient norm; the objective's parts, each the mean over the starts
of its discounted, survival-weighted sum along the rollout (the objective's own step weights): the goal kernel, the
cover, the other regularizers (torque, smoothness), the drop and the critic's bootstrap, which sum to minus the actor's
loss; the mean capped p_fail along the rollout; the critic's mean value at the starts. The trainer logs them.
"""

from __future__ import annotations

import dataclasses

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...optim import clip_grad_norm, flat, unflat
from ...rotations import T, mv3
from .. import networks as dn
from ..learner import Learner, LearnerCfg, lambda_return
from ..networks import Actor, Critic, FailureHead, WorldModel
from ..pen.learner import MACMIMIC_WM
from . import reward as rw
from .curriculum import WIDTHS
from .env import CONTEXT_FIELDS, NUM_ACTIONS, PULSE_PROB, PULSE_STD_PER_KG
from .task import CRITIC_DIM, LINK_BODIES, NUM_TASKS, OBS_DIM, XI_DIM, DexGoTask, unflatten_memory

ACT_DIM = NUM_ACTIONS  # 26: [a_p 3, a_r 3, a_q 20]
CMD = slice(6, NUM_ACTIONS)  # the finger command within the executed action u (and a_q within the action)
WM_SLICES = {"q_qd": (0, 40), "object": (40, 58), "wrist_vel": (58, 64), "gravity": (64, 67), "xi": (67, 79),
             "pulse": (79, 82), "geo": (82, 142), "u": (142, 168)}  # fmt: skip
WM_IN_DIM = 168
INVARIANT_DIM = 67  # x[:58], the wrist's velocities and gravity in the wrist frame: WM_SLICES 0:67
HEAD_STATE_DIM = INVARIANT_DIM + 1  # and the wrist's height
HEAD_SLICES = {"state": (0, 58), "wrist_vel": (58, 64), "gravity": (64, 67), "height": (67, 68),
               "context": (68, 330)}  # fmt: skip
HEAD_DIM = HEAD_STATE_DIM + CRITIC_DIM  # 330
HEIGHT = rw.SLICES["pW"][0] + 2  # the state's wrist z (world frame; the floor at z = 0)
# the world model's error floors: dex.networks' 52 (q, qd, the object's pose and velocities), then the wrist's position
# (m), rotation (rad), linear (m/s) and angular (rad/s) velocity
ERROR_FLOOR = np.concatenate((dn.ERROR_FLOOR, np.repeat(np.float32([0.001, 0.005, 0.02, 0.05]), 3))).astype(np.float32)
MASS, KP, KD = (CONTEXT_FIELDS.index(k) for k in ("mass", "kp", "kd"))  # xi's columns: 0, 3, 4
# a finite state (at rest, identity rotations) that replaces the first state of a window whose first record is invalid
PLACEHOLDER_STATE = np.zeros(rw.STATE_DIM, np.float32)
PLACEHOLDER_STATE[np.r_[slice(*rw.SLICES["RC"]), slice(*rw.SLICES["RW"])]] = np.tile(np.eye(3).reshape(-1), 2)
# the imagined objective's parts (diagnostics, ruling P3-i): the reward's terms (reward.REWARD_TERMS, each in one part):
# the goal kernel, the contact cover, the other regularizers (torque, smoothness), the drop; the critic's bootstrap apart
OBJECTIVE_PARTS = {"kernel": ("kernel",), "cover": ("cover",), "reg": ("torque", "smooth"), "drop": ("drop",)}
# the policy update's diagnostics (DexGoLearner._pi_diagnostics; the trainer's train_log.csv columns, in this order)
PI_DIAGNOSTICS = ("pi_gradnorm", *(f"imag_{k}" for k in OBJECTIVE_PARTS), "imag_boot", "imag_pfail", "v_start")


class DexGoLearner(Learner):
    def __init__(self, task: DexGoTask, xi_dim: int, cfg: LearnerCfg, seed: int = 0,
                 goal_kernel_wide: float = rw.GOAL_KERNEL_WIDE_OFF, torque_weight: float = rw.W_TORQUE,
                 drop_penalty: float = rw.R_DROP):  # fmt: skip
        """goal_kernel_wide: imagination's wide goal kernel W (reward.goal_kernel; 0: off, the paper's reward), the
        simulator's (DexGoTaskEnv's goal_kernel_wide); torque_weight: imagination's reward's torque term's weight
        (0.01, the paper's), the simulator's (DexGoTaskEnv's torque_weight; ruling P3-t); drop_penalty: its drop's
        reward (-30, the paper's; <= 0), the simulator's (ruling P3-u)."""
        self._goal_kernel_wide = rw.check_wide(goal_kernel_wide)  # read when the policy update is traced
        self._torque_weight = rw.check_torque_weight(torque_weight)  # likewise
        self._drop_penalty = rw.check_drop_penalty(drop_penalty)  # likewise
        on = [f for f in MACMIMIC_WM if getattr(cfg, f)]
        if on:
            raise ValueError(f"DexGoLearner: {', '.join(on)}: MacMimic's reorient world-model options (the cube's "
                             "geometry, the reorient task's constants) do not apply to DexGO")  # fmt: skip
        if cfg.imag_goal_frac > 0 or not cfg.soft_task:
            raise ValueError("DexGoLearner: imag_goal_frac and soft_task=False are reorient options (goals, the cage); "
                             "DexGO's imagined starts keep their goals and its drop rule is soft")  # fmt: skip
        if cfg.imag_vel_noise_4x:
            raise ValueError("DexGoLearner: imag_vel_noise_4x is the pen's velocity noise; DexGO observes none")
        if cfg.imag_obs_noise and not cfg.imag_obs_outliers:
            raise ValueError("DexGoLearner: imag_obs_outliers=False switches off the cube's observation outliers; "
                             "DexGO has none")  # fmt: skip
        if xi_dim != XI_DIM:
            raise ValueError(f"DexGoLearner: xi_dim {xi_dim}, DexGO's context has {XI_DIM} values")
        # ruling T7-b: the head's true branch always takes the next memory (LearnerCfg's shared default "recorded"
        # cannot be told apart from a choice of it; the learner's cfg shows what it does)
        super().__init__(task, xi_dim, dataclasses.replace(cfg, head_true_memory="next"), seed)
        self.widths = np.full(NUM_TASKS, WIDTHS[0])  # imagination's per-task kernel widths: a compiled input

    @property
    def goal_kernel_wide(self) -> float:
        """The wide goal kernel's width W of imagination's reward (0: off), fixed at construction."""
        return self._goal_kernel_wide

    @property
    def torque_weight(self) -> float:
        """The torque term's weight of imagination's reward, fixed at construction."""
        return self._torque_weight

    @property
    def drop_penalty(self) -> float:
        """The drop's reward of imagination's reward, fixed at construction."""
        return self._drop_penalty

    @property
    def widths(self) -> mx.array:
        """(15,): imagination's kernel width of each task (goals.TASKS order), the curriculum's (ruling I2)."""
        return self._flags["widths"]

    @widths.setter
    def widths(self, value) -> None:
        w = np.asarray(value, np.float32)
        if w.shape != (NUM_TASKS,) or not (np.isfinite(w) & (w > 0)).all():
            raise ValueError(f"widths: {NUM_TASKS} positive kernel widths, got {w}")
        # from NumPy: a concrete array (--overlap's learner thread has its own stream)
        self._flags["widths"] = mx.array(w)

    def _networks(self) -> None:
        cfg, task = self.cfg, self.task
        self.context_dim, self.wm_in = CRITIC_DIM, WM_IN_DIM
        self.actor = Actor(OBS_DIM, ACT_DIM)
        self.wm = WorldModel(WM_IN_DIM, task.num_contacts, cfg.wm_hidden, delta_dim=rw.DELTA_DIM,
                             error_floor=ERROR_FLOOR, integrate_fn=rw.integrate)  # fmt: skip
        self.fail = FailureHead(CRITIC_DIM, state_dim=HEAD_STATE_DIM)
        self.critic = Critic(CRITIC_DIM, cfg.critic_hidden)

    # ------------------------------------------------------------------ shared pieces
    def gains(self, xi):
        """Each world's finger PD stiffness and damping (xi's kp, kd columns)."""
        return xi[..., KP], xi[..., KD]

    def object_points(self, obj: mx.array) -> mx.array:
        """(..., n_points, 3): the surface points of the objects obj (the memory's index, a float)."""
        return mx.take(self.task.points, obj.astype(mx.int32), axis=0)

    def geometry(self, x: mx.array, points: mx.array) -> mx.array:
        """(..., 20, 3): task.geometry of the states x (the clean joints)."""
        u = rw.unpack(x)
        return self.task.geometry(u["q"], u["pC"], u["RC"], points)

    @staticmethod
    def invariant_state(x: mx.array) -> mx.array:
        """(..., 67): the state's joints and wrist-frame object channels (x[:58]), the wrist's linear and angular
        velocity in the wrist frame and gravity there, R_W^T (0, 0, -1): unchanged by any world rotation about z and
        any shift of the scene."""
        s = rw.unpack(x)
        RWt = T(s["RW"])
        return mx.concatenate((x[..., :58], mv3(RWt, s["vW"]), mv3(RWt, s["wW"]), -s["RW"][..., 2, :]), -1)

    def head_state(self, x: mx.array) -> mx.array:
        """(..., 68): the termination head's view of the state, HEAD_SLICES 0:68 (ruling T7-a): invariant_state and the
        wrist's height above the floor (world z; a turn about z or a horizontal shift leaves it)."""
        return mx.concatenate((self.invariant_state(x), x[..., HEIGHT : HEIGHT + 1]), -1)

    def head_features(self, x1: mx.array, ctx: mx.array) -> mx.array:
        """(..., 330): the termination head's input, head_state(x1) then the context critic_obs(x1, memory)."""
        return mx.concatenate((self.head_state(x1), ctx), -1)

    def wm_inputs(self, x, xi, pulse, u, points, geo=None):
        """(..., 168): the world model's inputs, WM_SLICES. pulse: the step's force pulse in the pre-step wrist frame;
        u: the executed action; points: each world's surface points; geo: the clean geometry(x) when the caller has it."""
        geo = self.geometry(x, points) if geo is None else geo
        return mx.concatenate((self.invariant_state(x), xi, pulse, geo.reshape(x.shape[:-1] + (3 * len(LINK_BODIES),)),
                               u), -1)  # fmt: skip

    def context(self, x, mem, xi, points, geo=None):
        """(..., 262): the critic's and the termination head's context of state x under memory mem, task.critic_obs."""
        return self.task.critic_obs(x, mem, xi, points, geo)

    def step_task(self, *args):
        raise NotImplementedError("DexGoLearner: the reorient task's step; DexGO's is in _rollout")

    def _true_step(self, x1, mem, action, u, contact, xi, points):
        """The termination head's input on a recorded transition: x1 with the memory advanced by the step's action,
        its finger command (u's) and the recorded contacts, as the environment's."""
        nxt = self.task.advance(mem, action, u[..., CMD], contact)
        return self.head_features(x1, self.context(x1, nxt, xi, points))

    def true_features(self, x1, m, action, u, contact, xi):
        """_true_step's head input (..., 330) for the flat recorded (pre-step) memory m."""
        mem = unflatten_memory(m)
        return self._true_step(x1, mem, action, u, contact, xi, self.object_points(mem["obj"]))

    def update_norms(self, x, x1, u, m, action, contact, pulse, xi, ok=None):
        """The world model's and the termination head's normalizers from real transitions as they are collected (the
        base class's `fixed` variant): the replay fields x, x1, u, m, action, contact, pulse, xi of the training worlds;
        ``ok`` (0-dim bool) skips the batch."""
        mem = unflatten_memory(m)
        points = self.object_points(mem["obj"])
        self.wm.norm.update(self.wm_inputs(x, xi, pulse, u, points), ok)
        self.wm.delta_norm.update(rw.difference(x, x1), ok)
        if not self.freeze_head:  # --freeze_head
            self.fail.norm.update(self._true_step(x1, mem, action, u, contact, xi, points), ok)

    # ------------------------------------------------------------------ world model + termination head
    def _wm_loss(self, w, lr_unused):
        c, task = self.cfg, self.task
        if "sym" in w:
            raise ValueError("DexGoLearner: world-model windows relabeled by the cube's symmetry (wm_cube_sym)")
        xi = w["xi"][:, 0]  # the window's context and object: its first step's (the mask ends it at a reset)
        points = self.object_points(unflatten_memory(w["m"][:, 0])["obj"])
        mask = w["mask"]
        live = mask > 0
        x = mx.where(live[:, :1], w["x"][:, 0], mx.array(PLACEHOLDER_STATE))  # finite where the window never counts
        geo = self.geometry(x, points)
        std = self.wm.error_std()
        losses, pred_feat, true_feat = [], [], []
        for j in range(c.wm_window):
            u, act, contact = w["u"][:, j], w["action"][:, j], w["contact"][:, j]
            mem = unflatten_memory(w["m"][:, j])  # the step's recorded memory
            x1, logit = self.wm(x, self.wm_inputs(x, xi, w["pulse"][:, j], u, points, geo))
            # a masked step's record may be non-finite (a broken world): compare it with the prediction itself, so it
            # contributes exactly 0 with a finite gradient (0 x NaN would poison the whole update)
            x1r = mx.where(live[:, j : j + 1], w["x1"][:, j], mx.stop_gradient(x1))
            e = ((rw.difference(x1, x1r) / std) ** 2).mean(-1)
            bce = (mx.logaddexp(0.0, logit) - logit * contact).sum(-1)
            losses.append(e + c.contact_weight * bce)
            geo = self.geometry(x1, points)  # the next step's input (with gradients); the head's features without
            xs1 = mx.stop_gradient(x1)
            nxt = task.advance(mem, act, u[..., CMD], mx.sigmoid(mx.stop_gradient(logit)))
            pred_feat.append(self.head_features(xs1, self.context(xs1, nxt, xi, points, mx.stop_gradient(geo))))
            # the recorded x1 under the environment's next memory (ruling T7-b)
            true_feat.append(self._true_step(x1r, mem, act, u, contact, xi, points))
            x = x1
        wm_loss = (mx.stack(losses, 1) * mask).sum() / mask.shape[0]
        return wm_loss, (mx.stack(pred_feat, 1), mx.stack(true_feat, 1))

    def _wm_update(self, w, lr, head=True):
        """The base class's world-model + termination-head update, each optimizer step skipped when its gradient is
        not finite (the policy update's guard): a non-finite record that reaches a counted step leaves the networks
        and their optimizer states as they were."""
        (loss, (pred, true)), g = nn.value_and_grad(self.wm, self._wm_loss)(w, lr)
        g, gn = clip_grad_norm(flat(g), 1.0)
        self.wm.update(unflat(self.opt_wm.step(flat(self.wm.trainable_parameters()), g, lr * self.cfg.wm_lr_mult,
                                               ok=mx.isfinite(gn))))  # fmt: skip
        if not head:  # --head_every: the termination head skips this batch (its features are then never computed)
            return loss / self.cfg.wm_window, mx.array(float("nan"))
        pred, true = mx.stop_gradient(pred), mx.stop_gradient(true)
        fl, gf = nn.value_and_grad(self.fail, self._fail_loss)(pred, true, w["terminated"], w["mask"], w["importance"])
        gf, gfn = clip_grad_norm(flat(gf), 1.0)
        fail_params = self.opt_fail.step(flat(self.fail.trainable_parameters()), gf, lr, ok=mx.isfinite(gfn))
        self.fail.update(unflat(fail_params))
        return loss / self.cfg.wm_window, fl

    # ------------------------------------------------------------------ policy and critic
    def _rollout(self, w, push_scale_unused, key):
        """Imagined rollouts from replay starts w (x, m, hist: the observation the policy acted on, xi); see the module
        docstring. The trainer's push scale is unused (DexGO's pulses are the simulator's, from the first step)."""
        c, task = self.cfg, self.task
        x, mem, xi, obs = w["x"], unflatten_memory(w["m"]), w["xi"], w["hist"]
        mem["sigma"] = (mem["task"] * self.widths).sum(-1)  # the task's width now (one-hot task: exact), ruling I2
        points = self.object_points(mem["obj"])  # once per batch: imagination keeps each start's object and goal
        kp, kd = self.gains(xi)
        pulse_std = PULSE_STD_PER_KG * xi[..., MASS]
        B = x.shape[0]
        keys = mx.random.split(key, 3 * c.horizon)
        survival, objective = mx.ones((B,)), mx.zeros((B,))
        geo = self.geometry(x, points)  # the clean geometry of the current state: world model, critic and head
        ctxs = [self.context(x, mem, xi, points, geo)]
        rs, conts, r_g, c_g = [], [], [], []
        # diagnostics (stop-gradient, ruling P3-i): each part's discounted, survival-weighted sum per start, with the
        # objective's step weights (gamma lam)^t S_t (lam = 1: the return's gamma^t S_t), and p_fail summed over steps
        lam = min(c.pi_lam, 1.0)
        parts, p_fail_sum = dict.fromkeys(OBJECTIVE_PARTS, mx.zeros((B,))), mx.zeros((B,))
        for t in range(c.horizon):
            a = self.actor(task.flatten_history(obs))
            if self._act_clip is not None:
                a = self._act_clip(a)
            cmd1 = task.finger_command(mem["cmd"], a[..., CMD])
            u = task.executed(a, cmd1)
            on = mx.random.uniform(shape=(B,), key=keys[3 * t]) < PULSE_PROB
            pulse = mx.random.normal((B, 3), key=keys[3 * t + 1]) * mx.where(on, pulse_std, 0.0)[:, None]
            if not c.imag_push:
                pulse = mx.zeros_like(pulse)
            x1, logit = self.wm(x, self.wm_inputs(x, xi, pulse, u, points, geo))
            p = mx.sigmoid(logit)
            tau = task.pd_torque(x1, cmd1, kp, kd)  # the post-step state's, as the simulator's last substep (ruling I1)
            d, _ = rw.soft_drop(x1, mem, p)  # its counter is advance()'s no_contact
            nxt = task.advance(mem, a, cmd1, p)
            geo = self.geometry(x1, points)
            ctx = self.context(x1, nxt, xi, points, geo)  # also the next step's critic input
            p_fail = mx.minimum(mx.sigmoid(self.fail(self.head_features(x1, ctx))), c.failure_clip)
            d = 1 - (1 - d) * (1 - p_fail * self.use_fail)
            r, terms, _ = rw.reward(x1, mem, a, p, tau, d, wide=self._goal_kernel_wide,
                                   torque_weight=self._torque_weight, drop_penalty=self._drop_penalty)
            weight = ((c.gamma * lam) ** t) * mx.stop_gradient(survival)
            for k, names in OBJECTIVE_PARTS.items():
                parts[k] = parts[k] + weight * mx.stop_gradient(sum((terms[n] for n in names[1:]), terms[names[0]]))
            p_fail_sum = p_fail_sum + mx.stop_gradient(p_fail)
            objective = objective + (c.gamma**t) * survival * r
            survival = survival * (1 - d)
            r_g.append(r), c_g.append(1 - d)
            rs.append(mx.stop_gradient(r)), conts.append(mx.stop_gradient(1 - d))
            ctxs.append(ctx)
            obs = task.actor_obs(x1, nxt, points, keys[3 * t + 2] if c.imag_obs_noise else None, geo=geo)
            x, mem = x1, nxt
        if c.pi_lam < 1.0:
            values = self.critic(mx.stack(ctxs[1:]))
            objective = lambda_return(r_g, c_g, values, c.gamma, c.pi_lam)
            # the lambda-return is linear in (rewards, values): its values' part is the return of zero rewards
            boot = lambda_return([mx.zeros((B,))] * c.horizon, conts, mx.stop_gradient(values), c.gamma, c.pi_lam)
        else:
            boot = (c.gamma**c.horizon) * survival * self.critic(ctxs[-1])
            objective = objective + boot
        diag = {f"imag_{k}": v.mean() for k, v in parts.items()}
        diag |= {"imag_boot": mx.stop_gradient(boot).mean(), "imag_pfail": p_fail_sum.mean() / c.horizon}
        return -objective.mean(), (mx.stack(ctxs), mx.stack(rs), mx.stack(conts), survival.mean(), diag)

    def _pi_diagnostics(self, extra, grad_norm, values):
        """The policy update's diagnostics (ruling P3-i), one dict of 0-dim arrays, PI_DIAGNOSTICS: the actor's pre-clip
        gradient norm; the imagined objective's parts (_rollout's imag_*: means over the starts, their sum minus the
        actor's loss); the mean predicted failure probability along the rollout (as imagination uses it: capped at
        failure_clip, before the use_fail switch); the critic's mean value at the imagined starts (after its normalizer
        took this batch, as the critic's targets see it)."""
        (diag,) = extra
        return (diag | {"pi_gradnorm": grad_norm, "v_start": values[0].mean()},)
