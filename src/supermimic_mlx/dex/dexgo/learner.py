# SPDX-License-Identifier: Apache-2.0
"""DexGO's world-model learner (the task of arXiv 2611.36195, implemented from the paper's description; DexGO has
released no code): MacMimic's method (supermimic_mlx.dex.learner.Learner: its optimizers, compiled updates,
termination-head switch and critic fit) on DexGO's task model (supermimic_mlx.dex.dexgo.task and reward), following the
pen's subclass (supermimic_mlx.dex.pen.learner). A world model learns the hand-object dynamics from the replay; the
actor is trained by backpropagating DexGO's differentiable reward through imagined rollouts, a critic bootstraps
beyond the horizon and a termination head models drops.

Networks: the actor 141 -> 26 (task.actor_obs -> the action); the world model 168 -> the 64-value state change
(reward.DELTA_DIM, integrated by reward.integrate: the wrist's part in its pre-step frame) and the 26 contact logits; the
critic on task.critic_obs (262); the termination head on the post-transition state and its critic_obs (76 + 262 = 338).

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
The world-frame memory fields (G_p, G_R) never reach a network: the world model gets the inputs above, the critic and
the termination head critic_obs (plan Call 3), the actor actor_obs.

World-model windows (B, k), from DexGoTaskEnv's record: x, x1, u, action, m, contact, terminated, pulse, xi. The
window's xi and object are its first step's (windows never cross a reset: the replay's mask ends them). Steps chain
x <- x1 (no state kicks: the pulse is an input). The termination head's predicted features at step j: the
stop-gradient predicted x1 with the memory advanced from the step's recorded memory m_j by its action, its finger
command and the predicted contact probabilities. The memory restarts from each step's record: every field but the
no-contact counter is then the recorded one, and goal switches (a reached goal chained into the next, which nothing
predicts) come from the records (my call). The true branch: the recorded x1 with m_j (head_true_memory "recorded") or
with m_j advanced by the recorded contacts ("next"; also the head normalizer's input, update_norms).

Imagination (plan Call 7), per step, in the environment's order (sim.DexGoTaskEnv.step):

    the critic's input critic_obs(x, memory)
    a = actor(observation)
    cmd1 = finger_command(memory cmd, a_q); u = executed(a, cmd1)
    pulse: with probability 0.25 per world, N(0, (2 N/kg x mass)^2) per axis, the simulator's distribution (isotropic,
           so drawn in the wrist frame directly); imag_push False: none
    x1, contact logits = world model(x, inputs(x, xi, pulse, u)); p = sigmoid(logits)
    tau = pd_torque(x, cmd1, kp, kd), the world's gains from xi
    d_rule = soft_drop(x1, memory, p)
    memory' = advance(memory, a, cmd1, p)
    d = 1 - (1 - d_rule)(1 - min(P_head(x1, critic_obs(x1, memory')), failure_clip) x use_fail)
    r = reward(x1, memory, a, p, tau, d): a drop costs -30 x the step's termination probability
    observation = actor_obs(x1, memory', the U(+-0.02 rad) finger noise if imag_obs_noise)

Each start keeps its goal for the whole horizon (advance leaves the goal fields); rewards are per control step. Each
start's object's surface points (task.points[obj]) are gathered once per batch, and one clean local-geometry pass per
state serves the world model's inputs, the critic and the head (the noisy observation takes its own: the noise moves
the links). The trainer sets `use_fail` before a policy update (a compiled input, as in the base class).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from ...rotations import T, mv3
from .. import networks as dn
from ..learner import Learner, LearnerCfg, lambda_return
from ..networks import Actor, Critic, FailureHead, WorldModel
from ..pen.learner import MACMIMIC_WM
from . import reward as rw
from .env import CONTEXT_FIELDS, NUM_ACTIONS, PULSE_PROB, PULSE_STD_PER_KG
from .task import CRITIC_DIM, LINK_BODIES, OBS_DIM, XI_DIM, DexGoTask, unflatten_memory

ACT_DIM = NUM_ACTIONS  # 26: [a_p 3, a_r 3, a_q 20]
CMD = slice(6, NUM_ACTIONS)  # the finger command within the executed action u (and a_q within the action)
WM_SLICES = {"q_qd": (0, 40), "object": (40, 58), "wrist_vel": (58, 64), "gravity": (64, 67), "xi": (67, 79),
             "pulse": (79, 82), "geo": (82, 142), "u": (142, 168)}  # fmt: skip
WM_IN_DIM = 168
HEAD_DIM = rw.STATE_DIM + CRITIC_DIM  # 338
# the world model's error floors: dex.networks' 52 (q, qd, the object's pose and velocities), then the wrist's position
# (m), rotation (rad), linear (m/s) and angular (rad/s) velocity
ERROR_FLOOR = np.concatenate((dn.ERROR_FLOOR, np.repeat(np.float32([0.001, 0.005, 0.02, 0.05]), 3))).astype(np.float32)
MASS, KP, KD = (CONTEXT_FIELDS.index(k) for k in ("mass", "kp", "kd"))  # xi's columns: 0, 3, 4


class DexGoLearner(Learner):
    def __init__(self, task: DexGoTask, xi_dim: int, cfg: LearnerCfg, seed: int = 0):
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
        super().__init__(task, xi_dim, cfg, seed)

    def _networks(self) -> None:
        cfg, task = self.cfg, self.task
        self.context_dim, self.wm_in = CRITIC_DIM, WM_IN_DIM
        self.actor = Actor(OBS_DIM, ACT_DIM)
        self.wm = WorldModel(WM_IN_DIM, task.num_contacts, cfg.wm_hidden, delta_dim=rw.DELTA_DIM,
                             error_floor=ERROR_FLOOR, integrate_fn=rw.integrate)  # fmt: skip
        self.fail = FailureHead(CRITIC_DIM, state_dim=rw.STATE_DIM)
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

    def wm_inputs(self, x, xi, pulse, u, points, geo=None):
        """(..., 168): the world model's inputs, WM_SLICES. pulse: the step's force pulse in the pre-step wrist frame;
        u: the executed action; points: each world's surface points; geo: the clean geometry(x) when the caller has it."""
        s = rw.unpack(x)
        geo = self.geometry(x, points) if geo is None else geo
        RWt = T(s["RW"])
        return mx.concatenate((x[..., :58], mv3(RWt, s["vW"]), mv3(RWt, s["wW"]), -s["RW"][..., 2, :], xi, pulse,
                               geo.reshape(x.shape[:-1] + (3 * len(LINK_BODIES),)), u), -1)  # fmt: skip

    def context(self, x, mem, xi, points, geo=None):
        """(..., 262): the critic's and the termination head's context of state x under memory mem, task.critic_obs."""
        return self.task.critic_obs(x, mem, xi, points, geo)

    def step_task(self, *args):
        raise NotImplementedError("DexGoLearner: the reorient task's step; DexGO's is in _rollout")

    def _true_step(self, x1, mem, action, u, contact, xi, points):
        """The termination head's input on a recorded transition: x1 with the memory advanced by the step's action,
        its finger command (u's) and the recorded contacts, as the environment's."""
        nxt = self.task.advance(mem, action, u[..., CMD], contact)
        return mx.concatenate((x1, self.context(x1, nxt, xi, points)), -1)

    def true_features(self, x1, m, action, u, contact, xi):
        """_true_step's head input (..., 338) for the flat recorded (pre-step) memory m."""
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
        xi = w["xi"][:, 0]  # the window's context and object: its first step's (no reset inside a window)
        points = self.object_points(unflatten_memory(w["m"][:, 0])["obj"])
        x = w["x"][:, 0]
        geo = self.geometry(x, points)
        std = self.wm.error_std()
        losses, pred_feat, true_feat = [], [], []
        for j in range(c.wm_window):
            u, act, contact, x1r = w["u"][:, j], w["action"][:, j], w["contact"][:, j], w["x1"][:, j]
            mem = unflatten_memory(w["m"][:, j])  # the step's recorded memory
            x1, logit = self.wm(x, self.wm_inputs(x, xi, w["pulse"][:, j], u, points, geo))
            e = ((rw.difference(x1, x1r) / std) ** 2).mean(-1)
            bce = (mx.logaddexp(0.0, logit) - logit * contact).sum(-1)
            losses.append(e + c.contact_weight * bce)
            geo = self.geometry(x1, points)  # the next step's input (with gradients); the head's features without
            xs1 = mx.stop_gradient(x1)
            nxt = task.advance(mem, act, u[..., CMD], mx.sigmoid(mx.stop_gradient(logit)))
            pred_feat.append(mx.concatenate((xs1, self.context(xs1, nxt, xi, points, mx.stop_gradient(geo))), -1))
            if c.head_true_memory == "next":  # the recorded x1 under the memory advanced by the recorded contacts
                true_feat.append(self._true_step(x1r, mem, act, u, contact, xi, points))
            else:  # upstream: the recorded x1 under the step's recorded memory
                true_feat.append(mx.concatenate((x1r, self.context(x1r, mem, xi, points)), -1))
            x = x1
        mask = w["mask"]
        wm_loss = (mx.stack(losses, 1) * mask).sum() / mask.shape[0]
        return wm_loss, (mx.stack(pred_feat, 1), mx.stack(true_feat, 1))

    # ------------------------------------------------------------------ policy and critic
    def _rollout(self, w, push_scale_unused, key):
        """Imagined rollouts from replay starts w (x, m, hist: the observation the policy acted on, xi); see the module
        docstring. The trainer's push scale is unused (DexGO's pulses are the simulator's, from the first step)."""
        c, task = self.cfg, self.task
        x, mem, xi, obs = w["x"], unflatten_memory(w["m"]), w["xi"], w["hist"]
        points = self.object_points(mem["obj"])  # once per batch: imagination keeps each start's object and goal
        kp, kd = self.gains(xi)
        pulse_std = PULSE_STD_PER_KG * xi[..., MASS]
        B = x.shape[0]
        keys = mx.random.split(key, 3 * c.horizon)
        survival, objective = mx.ones((B,)), mx.zeros((B,))
        geo = self.geometry(x, points)  # the clean geometry of the current state: world model, critic and head
        ctxs = [self.context(x, mem, xi, points, geo)]
        rs, conts, r_g, c_g = [], [], [], []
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
            tau = task.pd_torque(x, cmd1, kp, kd)
            d, _ = rw.soft_drop(x1, mem, p)  # its counter is advance()'s no_contact
            nxt = task.advance(mem, a, cmd1, p)
            geo = self.geometry(x1, points)
            ctx = self.context(x1, nxt, xi, points, geo)  # also the next step's critic input
            p_fail = mx.minimum(mx.sigmoid(self.fail(mx.concatenate((x1, ctx), -1))), c.failure_clip)
            d = 1 - (1 - d) * (1 - p_fail * self.use_fail)
            r, _, _ = rw.reward(x1, mem, a, p, tau, d)
            objective = objective + (c.gamma**t) * survival * r
            survival = survival * (1 - d)
            r_g.append(r), c_g.append(1 - d)
            rs.append(mx.stop_gradient(r)), conts.append(mx.stop_gradient(1 - d))
            ctxs.append(ctx)
            obs = task.actor_obs(x1, nxt, points, keys[3 * t + 2] if c.imag_obs_noise else None, geo=geo)
            x, mem = x1, nxt
        if c.pi_lam < 1.0:
            objective = lambda_return(r_g, c_g, self.critic(mx.stack(ctxs[1:])), c.gamma, c.pi_lam)
        else:
            objective = objective + (c.gamma**c.horizon) * survival * self.critic(ctxs[-1])
        return -objective.mean(), (mx.stack(ctxs), mx.stack(rs), mx.stack(conts), survival.mean())
