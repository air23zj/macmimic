"""The learner of the Hand 2 pen spin (MLX): the reorient learner's method (supermimic_mlx.dex.learner.Learner: its
optimizers, compiled updates, termination-head switch and critic fit) on the pen task (supermimic_mlx.dex.pen.task),
adapted as Dex-Supermimic documents its pen adaptation (method only; this is the repository's own code).

Networks: the actor 155 -> 20 (the single-frame policy observation); the world model (x 58, simulator context xi 46,
the wrench acting during the step 174 (the robot's 28 bodies then the pen, world frame: the replay's `wrench`), the
executed joint target 20) -> the 52-value state change and 15 self-collision logits; the critic on the task's critic
observation (301); the termination head on the post-transition state and its context (58 + 368: the critic
observation, the overcurrent charge 20, clip time x dt, xi), trained on the replay's real terminations (drops and
unstable steps: `terminated`, never a clip's end).

World-model windows take each step's wrench from the replay; the task memory is recursed on the predicted states by
PenTask.advance (the overcurrent charge from the PD torque of the predicted pre-step state). On recorded transitions
(the termination head's normalizer and its true branch with the next memory) the charge takes the replay's actuator
forces (`tau`), as the environment's own memory does. The pen has no state kicks (the replay's push is zero), so a
window chains x <- x1. The reorient learner's cube options (its geometry inputs, symmetry, goals, pushes, outliers,
hard logic) are errors here, not ignored.

Imagination, per step, in the environment's order (supermimic_mlx.dex.pen.sim.PenEnv.step):

    ref = the reference at the memory's clip time (PenReference.lookup: exact, holding frame 0 while time < 0)
    the critic's input critic_obs(x, ref, memory)
    a = actor(observation)
    the action freeze (emulate_freeze: events.freeze_step's rule at the curriculum level `level`)
    target, c = controller(a, c1, ref q, the world's encoder bias, frozen joints held at the last executed target)
    x1, collision logits = world model(x, xi, the start's wrench (held over the horizon), target)
    tau = the PD law on (x, target) with the world's gain ratios (xi) and force limits (memory)
    r = PenTask.reward on x1 (pose and joints) with ref, the pre-step memory, a, tau, the collision probabilities
    d = the soft termination of x1 against ref; 1 on the step that tracks the clip's last frame (no bootstrap past it)
    memory <- PenTask.advance(...) and the freeze state
    d <- 1 - (1 - d) (1 - min(P_head(x1, next context), failure_clip) x use_fail)
    the camera tick on x1 (camera.emulate: bias, jitter, lag, dropout); the observation of x1 with the next reference
    and the policy group's noise (imag_vel_noise_4x: the velocity noise 4x the simulator's, as Dex-Supermimic)

No pushes (the pen's disturbances are the held wrench). The trainer sets `level` (the environment's curriculum level)
and `use_fail` before a policy update; both are inputs of the compiled updates.
"""

from __future__ import annotations

import copy
import dataclasses

import mlx.core as mx

from ..learner import Learner, LearnerCfg, lambda_return
from ..mdp import difference
from ..networks import Actor, Critic, FailureHead, WorldModel
from .camera import emulate
from .task import NJ, PenCfg, PenReference, PenTask, unflatten_memory

OBS_DIM = 155  # PenTask.actor_obs
CRITIC_DIM = 301  # PenTask.critic_obs
WRENCH_DIM = 29 * 6  # PenEnv's record: the robot entity's 28 bodies then the pen, (force, torque)
IMAG_VEL_NOISE_4X = 0.2  # before the 0.25 scale: 0.25 (qd + U(+-0.2)) = 0.25 qd + U(+-0.05)
# the MacMimic world-model options of LearnerCfg: the cube's geometry (or the reorient task's physics constants)
MACMIMIC_WM = ("wm_gravity", "wm_hand_geom", "wm_geom_reuse_fk", "wm_hand_sdf", "wm_hand_vel", "wm_kin_prior", "wm_geom_sg")  # fmt: skip


def emulate_freeze(mem: dict, level: mx.array, key: mx.array, cfg: PenCfg = PenCfg()):
    """supermimic_mlx.dex.pen.events.freeze_step in MLX, on the memory entries frozen / freeze_left / age at the
    curriculum level `level` (0-dim): (the new freeze mask (float 0 / 1), its remaining steps, the joints the
    controller holds (bool)). The same rule and distributions, not the same samples: a running freeze counts down and
    ends at 0 without restarting that step; a free world starts one with probability freeze_prob x level on
    freeze_joints joints for U{min .. max(round(min + (max - min) level), min)} steps (half to even, as Python's round);
    nothing applies on a world's first step after a reset (age 0)."""
    k_fire, k_pick, k_len = mx.random.split(key, 3)
    left = mem["freeze_left"]
    active = left > 0
    left = mx.where(active, left - 1, left)
    frozen = (mem["frozen"] > 0.5) & (left > 0)[..., None]
    fire = ~active & (mx.random.uniform(shape=left.shape, key=k_fire) < cfg.freeze_prob * level)
    pick = mx.argsort(mx.random.uniform(shape=frozen.shape, key=k_pick), -1)[..., : cfg.freeze_joints]
    pick = (pick[..., None] == mx.arange(frozen.shape[-1])).any(-2)  # freeze_joints joints, uniform, no repeats
    lo = cfg.freeze_min_steps
    hi = mx.maximum(mx.round(lo + (cfg.freeze_max_steps - lo) * level), lo)
    steps = mx.minimum(mx.floor(lo + mx.random.uniform(shape=left.shape, key=k_len) * (hi - lo + 1)), hi)
    frozen = mx.where(fire[..., None], pick, frozen)
    left = mx.where(fire, steps, left)
    return frozen.astype(mx.float32), left, frozen & (mem["age"] > 0)[..., None]


class PenLearner(Learner):
    def __init__(self, task: PenTask, xi_dim: int, cfg: LearnerCfg, seed: int = 0, *, ref: PenReference):
        """ref: the environment's reference (PenEnv.ref): the memory's clip start / time index its frames."""
        on = [f for f in MACMIMIC_WM if getattr(cfg, f)]
        if on:
            raise ValueError(f"PenLearner: {', '.join(on)}: MacMimic's reorient world-model options (the cube's "
                             "geometry, the reorient task's constants) stay off for the pen")  # fmt: skip
        if cfg.imag_goal_frac > 0 or not cfg.soft_task:
            raise ValueError("PenLearner: imag_goal_frac and soft_task=False are reorient options (goals, the cage)")
        if not cfg.imag_push or (cfg.imag_obs_noise and not cfg.imag_obs_outliers):
            raise ValueError("PenLearner: imag_push=False and imag_obs_outliers=False switch off the cube's imagined "
                             "pushes and observation outliers; the pen has neither")  # fmt: skip
        self.ref = ref
        super().__init__(task, xi_dim, cfg, seed)
        self.obs_task = task  # the task whose policy-group noise imagination's observations get
        if cfg.imag_vel_noise_4x:
            self.obs_task = copy.copy(task)
            self.obs_task.cfg = dataclasses.replace(task.cfg, joint_vel_noise=IMAG_VEL_NOISE_4X)
        self._flags["level"] = mx.array(0.0)  # the freeze's curriculum level: a compiled input, as use_fail

    def _networks(self) -> None:
        cfg, task = self.cfg, self.task
        self.context_dim = CRITIC_DIM + NJ + 1 + self.xi_dim  # critic observation, charge, clip time x dt, xi
        self.wm_in = 58 + self.xi_dim + WRENCH_DIM + NJ
        self.actor = Actor(OBS_DIM, NJ)
        self.wm = WorldModel(self.wm_in, task.num_contacts, cfg.wm_hidden)
        self.fail = FailureHead(self.context_dim)
        self.critic = Critic(CRITIC_DIM, cfg.critic_hidden)

    @property
    def level(self) -> mx.array:
        return self._flags["level"]

    @level.setter
    def level(self, value) -> None:
        self._flags["level"] = mx.array(float(value), mx.float32)

    # ------------------------------------------------------------------ shared pieces
    def reference(self, mem: dict) -> dict:
        return self.ref.lookup(mem["time"], mem["start"], mem["length"])

    def wm_inputs(self, x, xi, wrench, u):
        return mx.concatenate((x, xi, wrench, u), -1)

    def context(self, x, mem, xi, frame=None):
        """(..., 368) the termination head's context of state x under memory mem: the critic observation (``frame``
        when the caller has it), the overcurrent charge, clip time x dt, xi."""
        frame = self.task.critic_obs(x, self.reference(mem), mem) if frame is None else frame
        return mx.concatenate((frame, mem["charge"], (mem["time"] * self.task.dt)[..., None], xi), -1)

    def step_task(self, *args):
        raise NotImplementedError("PenLearner: the reorient task's step; the pen's is in _rollout")

    def _true_step(self, x1, mem, action, u, c, tau, xi):
        """The termination head's input on a recorded transition and the next memory (PenTask.advance with the
        recorded actuator forces tau, as the environment's)."""
        nxt = self.task.advance(mem, action, u, c, tau, mem["limits"])
        return mx.concatenate((x1, self.context(x1, nxt, xi)), -1), nxt

    def true_features(self, x1, m, action, u, c, tau, xi):
        """_true_step's head input for flat recorded memory m."""
        return self._true_step(x1, unflatten_memory(m), action, u, c, tau, xi)[0]

    def update_norms(self, x, x1, u, m, action, c, wrench, tau, xi, ok=None):
        """The world model's and the termination head's normalizers from real transitions as they are collected (the
        base class's `fixed` variant): replay fields x, x1, u (executed target), m, action, c (the controller's new EMA
        state), wrench, tau of the training worlds; ``ok`` (0-dim bool) skips the batch."""
        self.wm.norm.update(self.wm_inputs(x, xi, wrench, u), ok)
        self.wm.delta_norm.update(difference(x, x1), ok)
        if not self.freeze_head:  # --freeze_head
            self.fail.norm.update(self.true_features(x1, m, action, u, c, tau, xi), ok)

    # ------------------------------------------------------------------ world model + termination head
    def _wm_loss(self, w, lr_unused):
        c, task = self.cfg, self.task
        if "sym" in w:
            raise ValueError("PenLearner: world-model windows relabeled by the cube's symmetry (wm_cube_sym)")
        x, mem, xi = w["x"][:, 0], unflatten_memory(w["m"][:, 0]), w["xi"]
        mem_t = mem
        kp, kd = self.gains(xi)
        std = self.wm.error_std()
        losses, pred_feat, true_feat = [], [], []
        for j in range(c.wm_window):
            u, act, ema = w["u"][:, j], w["action"][:, j], w["c"][:, j]
            x1, logit = self.wm(x, self.wm_inputs(x, xi, w["wrench"][:, j], u))
            e = ((difference(x1, w["x1"][:, j]) / std) ** 2).mean(-1)
            bce = (mx.logaddexp(0.0, logit) - logit * w["contact"][:, j]).sum(-1)
            losses.append(e + c.contact_weight * bce)
            xs, xs1 = mx.stop_gradient(x), mx.stop_gradient(x1)
            mem = task.advance(mem, act, u, ema, task.pd_torque(xs, u, kp, kd, mem["limits"]), mem["limits"])
            pred_feat.append(mx.concatenate((xs1, self.context(xs1, mem, xi)), -1))
            if c.head_true_memory == "next":  # the same recursion on the recorded states and forces
                feat, mem_t = self._true_step(w["x1"][:, j], mem_t, act, u, ema, w["tau"][:, j], xi)
            else:  # upstream: the recorded state x1 under the step's recorded memory
                x1r = w["x1"][:, j]
                feat = mx.concatenate((x1r, self.context(x1r, unflatten_memory(w["m"][:, j]), xi)), -1)
            true_feat.append(feat)
            x = x1
        mask = w["mask"]
        wm_loss = (mx.stack(losses, 1) * mask).sum() / mask.shape[0]
        return wm_loss, (mx.stack(pred_feat, 1), mx.stack(true_feat, 1))

    # ------------------------------------------------------------------ policy and critic
    def _rollout(self, w, push_scale_unused, key):
        """Imagined rollouts from replay starts w (x, m, hist: the observation, wrench, xi); see the module docstring."""
        c, task = self.cfg, self.task
        x, mem, xi, wrench, obs = w["x"], unflatten_memory(w["m"]), w["xi"], w["wrench"], w["hist"]
        kp, kd = self.gains(xi)
        B = x.shape[0]
        keys = mx.random.split(key, 3 * c.horizon)
        survival, objective = mx.ones((B,)), mx.zeros((B,))
        ref = self.reference(mem)
        frames = [task.critic_obs(x, ref, mem)]
        rs, conts, r_g, c_g = [], [], [], []
        for t in range(c.horizon):
            a = self.actor(obs)
            if self._act_clip is not None:
                a = self._act_clip(a)
            frozen, left, applied = emulate_freeze(mem, self.level, keys[3 * t], task.cfg)
            target, ema = task.controller(a, mem["c1"], ref["q"], mem["bias"], frozen=applied, held=mem["held"])
            x1, logit = self.wm(x, self.wm_inputs(x, xi, wrench, target))
            tau = task.pd_torque(x, target, kp, kd, mem["limits"])
            r, _ = task.reward(x1, x1, ref, mem, a, tau, mx.sigmoid(logit), mem["limits"])
            d = mx.where(task.reference_end(mem), 1.0, task.soft_terminated(x1, ref))
            nxt = task.advance(mem, a, target, ema, tau, mem["limits"])
            nxt.update(frozen=frozen, freeze_left=left)
            ref = self.reference(nxt)
            frame = task.critic_obs(x1, ref, nxt)  # also the next step's critic input (the camera leaves it as is)
            head = mx.concatenate((x1, self.context(x1, nxt, xi, frame)), -1)
            p_fail = mx.minimum(mx.sigmoid(self.fail(head)), c.failure_clip)
            d = 1 - (1 - d) * (1 - p_fail * self.use_fail)
            objective = objective + (c.gamma**t) * survival * r
            survival = survival * (1 - d)
            r_g.append(r), c_g.append(1 - d)
            rs.append(mx.stop_gradient(r)), conts.append(mx.stop_gradient(1 - d))
            frames.append(frame)
            x = x1
            shown, mem = emulate(nxt, x[:, 40:43], x[:, 43:52].reshape(B, 3, 3), keys[3 * t + 1], task.cfg)
            obs = self.obs_task.actor_obs(x, ref, mem, shown, keys[3 * t + 2] if c.imag_obs_noise else None)
        if c.pi_lam < 1.0:
            objective = lambda_return(r_g, c_g, self.critic(mx.stack(frames[1:])), c.gamma, c.pi_lam)
        else:
            objective = objective + (c.gamma**c.horizon) * survival * self.critic(frames[-1])
        return -objective.mean(), (mx.stack(frames), mx.stack(rs), mx.stack(conts), survival.mean())
