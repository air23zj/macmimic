# SPDX-License-Identifier: Apache-2.0
"""DexGO's task environment (arXiv 2611.36195, implemented from the paper's description; DexGO has released no code):
the trainer's environment. DexGoTaskEnv wraps DexGoEnv (wrist-frame action) with the grasp library's goals
(goals.GoalSampler), the kernel-width curriculum (curriculum.Curriculum), the task model's observation and memory
(task.DexGoTask) and reward.py's reward, drop rule and success checks; it manages episodes, emits the replay record the
world-model learner consumes, and runs evaluation episodes.

Modes.
    "train": Table S1 randomization and force pulses, the U(+-0.02 rad) finger observation noise (a fresh MLX key every
        observation), 600-step episodes. A reset draws its task from the curriculum (a task feasible for no object is
        redrawn, up to 8 times, then L), the object uniformly among those the task is feasible for, then
        GoalSampler.episode (the start grasp's finger_cmd, finger_q where it has none). A goal reached chains into the
        next from the reached one.
    "eval" (plan Call 8): each object's own physics (randomize False, no pulses), no observation noise, 1,200-step
        episodes. Episodes are given (start_episodes) and end at default success; no curriculum, no chaining.
randomize, obs_noise and max_steps override a mode's defaults. goal_kernel_wide W > 0 adds the wide goal kernel to the
reward (reward.goal_kernel_np; ruling P3-h, --goal_kernel_wide: a deviation from the paper's reward, off by default);
the success counters and the evaluation criteria do not see it. wrist_track (env.WRIST_TRACKS; ruling P3-m,
--wrist_track) sets how the wrist follows its commanded step within a control step: snap (the default here), ramp or
soft.

One control step (step()), every world:
    1. the pre-step state x, context xi, memory and the observation the policy saw;
    2. DexGoEnv.step(action), x1 = pack_state of the post-physics state;
    3. unstable: DexGoEnv.unstable(), or a non-finite x or x1 (counted with DexGoEnv's nonfinite cause);
    4. on x1 against the pre-step memory's goal: E_t, the no-contact counter nc1, the drop rule, the reward (with the
       drop's -30), and the success counters: succ (consecutive steps with E_t < sigma), succ1 (E_t < 1); in eval
       mode the default and relaxed counters (reward.eval_ok_np);
    5. terminated = drop or unstable; done = terminated, the episode at max_steps or (eval) default success (an idle
       eval world only when terminated); tol_hit (succ1 reached 5 during the goal) and the goal or relaxed success
       are credited only on a step that is not terminated;
    6. the memory advanced (DexGoTask.advance) and the executed action u = executed(a, cmd1);
    7. goals reached (succ >= 5, not terminated). Train: the success reported to the curriculum; unless the episode
       ends this step, the next goal starts from the reached one: its task drawn from the curriculum (up to 8 redraws
       while it has no eligible target from the old target grasp, then L), next_goal from start = the old target and
       G0 = the old G*, its width and level snapshotted, its anchor x1's pC, the counters cleared. Eval: the default
       counter at 5 ends the episode with success;
    8. ended episodes scored (train, plan Call 6: a drop is a failure; a time-out a failure if its goal ran at least
       MIN_SCORED_GOAL steps, else discarded; an unstable episode is not scored; a goal reached on the time-out's step
       was reported in 7 and nothing more), then their worlds reset into new episodes: sampled (train), the next
       queued spec, or idle (eval);
    9. the post-reset observation of every world: one compiled MLX call (a noise key in train mode);
   10. the record and info.
The curriculum is sampled once per batch of goal draws (the step's chained goals, the step's resets), never per world.

Record (replay_fields(); float32 unless noted), one row per world: x (76, pre-step), x1 (76, post-physics and
pre-reset), u (26, executed(a, cmd1)), action (26, clipped), m (164, the pre-step memory, task.flatten_memory), hist
(141, the observation the policy acted on), contact (26 flags of x1), pulse (3, the force pulse that acted during the
step, in the pre-step wrist frame), xi (12, the context in force during the step), reward, terminated, done, valid
(bool). A world reset during the step keeps its pre-reset x, m, hist and xi (Review Focus 5): the record describes the
transition the world made, the new episode starts with the next record. valid: stable, finite x, x1 and reward, and
(eval) a world running an episode.

Info: ended (episodes ended), reward (mean over valid worlds), unstable, unstable_causes ({cause: worlds} over
env.UNSTABLE_CAUSES; a world counts under each of its causes), goals (goals reached this step); for the ended episodes
episode_goals (goals reached in the episode), episode_len (control steps), drops (ended by a drop) and
episode_unstable (ended because the simulation broke); eval:
finished, a list of {spec, success_default, success_relaxed, drop, unstable, steps}, one per ended episode. In eval,
idle worlds count nowhere: they run the idle episode (object 0's first grasp, the wrist upright, an L goal at G0) with
no time limit or success, and restart it only when it breaks (a drop or instability).

Memory (task.MEM_DIMS) at a goal's start: G*, C* (the target grasp's object_in_wrist) and q* (its finger_q), sigma (the
curriculum's width of the task when the goal starts; in eval EVAL_SIGMA), the task one-hot, the object index, and the
anchor (the object's measured wrist-frame position, pC, at the goal's start, chained goals included); an episode's
start also sets cmd (the env's command after the reset), a1 = a2 = 0, the reset state's contacts, no_contact = age = 0.
The memory is kept as NumPy arrays (the NumPy mirror is the source of every edit) and handed to MLX as fresh arrays, so
no edit ever writes through an MLX alias (advance() shares arrays between memories).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ... import nprot
from . import reward as rw
from . import scene as sc
from .curriculum import TOLERANCE, WIDTHS, Curriculum
from .env import NF, NUM_ACTIONS, NUM_CONTACTS, WRIST_POS_STEP, DexGoEnv
from .goals import TASKS, EpisodeSpec, GoalSampler, task_index
from .objects import ObjectParams
from .task import MEM_DIM, MEM_KEYS, NUM_TASKS, OBS_DIM, XI_DIM, DexGoTask, reset_memory, shape_features

MODES = ("train", "eval")
TASK = "dexgo"
TRAIN_STEPS = 600  # control steps per training episode
EVAL_STEPS = 1200  # per evaluation episode
MIN_SCORED_GOAL = 300  # steps: a goal cut off by the episode limit counts as a failure only if it ran this long
MAX_REDRAWS = 8  # extra curriculum draws for a task with no eligible target, before falling back to L
EVAL_SIGMA = WIDTHS[-1]  # the kernel width of evaluation goals (their reward only): the curriculum's narrowest
L_TASK = TASKS.index("L")
CENTRE = np.asarray(sc.WORKSPACE_CENTRE, np.float64)


@dataclass(frozen=True, eq=False)
class _Grasps:
    """One object's library grasps as arrays."""

    object_in_wrist: np.ndarray  # (n, 7): C_p = [:, :3]
    C_R: np.ndarray  # (n, 3, 3)
    finger_q: np.ndarray  # (n, 20)
    finger_cmd: np.ndarray  # (n, 20), NaN rows where the grasp has none (the reset then commands finger_q)


def _grasp_arrays(sampler: GoalSampler, obj: int) -> _Grasps:
    gs = [sampler.grasp(obj, i) for i in range(sampler.num_grasps(obj))]
    oiw = np.array([g.object_in_wrist for g in gs], np.float64).reshape(-1, 7)
    return _Grasps(
        object_in_wrist=oiw,
        C_R=nprot.quat_to_mat(oiw[:, 3:]),
        finger_q=np.array([g.finger_q for g in gs], np.float64).reshape(-1, NF),
        finger_cmd=np.array(
            [np.full(NF, np.nan) if g.finger_cmd is None else g.finger_cmd for g in gs], np.float64
        ).reshape(-1, NF),
    )


def _flatten_np(mem: dict) -> np.ndarray:
    """task.flatten_memory of a NumPy memory: (N, MEM_DIM) float32, a new array."""
    n = mem["age"].shape[0]
    return np.concatenate([mem[k].reshape(n, -1) for k in MEM_KEYS], -1).astype(np.float32)


class DexGoTaskEnv:
    """N worlds of DexGO's task: goals from the grasp library, the curriculum (train), episodes, the replay record."""

    task_name = TASK

    def __init__(self, num_envs: int, objects: list[ObjectParams], library: dict, seed: int = 0, mode: str = "train",
                 nthread: int | None = None, randomize: bool | None = None, obs_noise: bool | None = None,
                 max_steps: int | None = None, goal_kernel_wide: float = rw.GOAL_KERNEL_WIDE_OFF,
                 wrist_track: str = "snap", wrist_pos_step: float = WRIST_POS_STEP,
                 torque_weight: float = rw.W_TORQUE, drop_penalty: float = rw.R_DROP, substeps: int = 1):  # fmt: skip
        """objects: the objects worlds may hold; library: {oid: grasps}, from grasps.load_library(path, objects) (every
        object needs grasps, else ValueError); randomize, obs_noise, max_steps: None for the mode's defaults;
        goal_kernel_wide: the reward's wide goal kernel W (0: off, the paper's reward; reward.check_wide); wrist_track:
        how the wrist follows its target within a control step (env.WRIST_TRACKS; ruling P3-m); wrist_pos_step: its
        translation per control step at |a_p| = 1, m (env.DexGoEnv; ruling P3-p), also the task's executed action;
        torque_weight: the reward's torque term's weight (0.01, the paper's; reward.check_torque_weight; ruling P3-t);
        drop_penalty: the reward of a drop (-30, the paper's; <= 0; reward.check_drop_penalty; ruling P3-u);
        substeps: the simulator's physics steps split into this many (env.DexGoEnv; 1, the scene's)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.goal_kernel_wide = rw.check_wide(goal_kernel_wide)
        self.torque_weight = rw.check_torque_weight(torque_weight)
        self.drop_penalty = rw.check_drop_penalty(drop_penalty)
        self.N, self.mode, self.objects = num_envs, mode, list(objects)
        self.train = mode == "train"
        randomize = self.train if randomize is None else bool(randomize)
        self.obs_noise = self.train if obs_noise is None else bool(obs_noise)
        self.max_steps = (TRAIN_STEPS if self.train else EVAL_STEPS) if max_steps is None else int(max_steps)
        self.sampler = GoalSampler(library, self.objects)
        empty = [p.oid for i, p in enumerate(self.objects) if self.sampler.num_grasps(i) == 0]
        if empty:
            raise ValueError(f"objects without library grasps (oids): {empty}")
        self.env = DexGoEnv(num_envs, self.objects, seed, nthread=nthread, randomize=randomize, action_frame="wrist",
                            wrist_track=wrist_track, wrist_pos_step=wrist_pos_step, substeps=substeps)  # fmt: skip
        self.wrist_track, self.wrist_pos_step = self.env.wrist_track, self.env.wrist_pos_step
        self.task = DexGoTask(self.env.model, self.objects, wrist_pos_step=self.wrist_pos_step)
        self.curriculum = Curriculum() if self.train else None
        self.rng = np.random.default_rng([seed, 1])  # goals; the env draws its physics from its own stream
        self.key = mx.random.key(seed)
        self.step_counter = 0
        # per object: shape features (xi), grasp arrays; per task: the objects it is feasible for
        self._shape = np.stack([shape_features(p) for p in self.objects]).astype(np.float32)
        self._grasps = [_grasp_arrays(self.sampler, i) for i in range(len(self.objects))]
        self._task_objects = [np.array([i for i in range(len(self.objects)) if self.sampler.feasible(i, t)], np.int64)
                              for t in range(NUM_TASKS)]  # fmt: skip
        # per world: the episode, its current goal and the success counters
        n = num_envs
        self.specs: list[EpisodeSpec | None] = [None] * n  # the episode's start and first goal
        self.active = np.full(n, self.train)  # eval: running a given episode (else idle: no outcome, invalid records)
        self.age = np.zeros(n, np.int64)  # control steps in the episode
        self.episode_goals = np.zeros(n, np.int64)  # goals reached in the episode
        self.goal_task = np.zeros(n, np.int64)
        self.goal_target = np.zeros(n, np.int64)  # the target grasp (a chained goal's start)
        self.goal_G_p = np.zeros((n, 3))  # G*, float64 (a chained goal's G0)
        self.goal_G_R = np.tile(np.eye(3), (n, 1, 1))
        self.goal_level = np.full(n, -1, np.int64)  # the curriculum level when the goal started (-1 in eval)
        self.goal_age = np.zeros(n, np.int64)  # control steps since the goal started
        self.succ = np.zeros(n, np.int64)  # consecutive steps with E_t < sigma
        self.succ1 = np.zeros(n, np.int64)  # with E_t < TOLERANCE
        self.tol_hit = np.zeros(n, bool)  # succ1 reached SUCCESS_STEPS during the goal
        self.ok_default = np.zeros(n, np.int64)  # eval: consecutive steps meeting the default criteria
        self.ok_relaxed = np.zeros(n, np.int64)
        self.relaxed_hit = np.zeros(n, bool)  # eval: relaxed success during the episode
        self.queue: deque[EpisodeSpec] = deque()  # eval: specs waiting for a world
        self._obs = mx.compile(self._observe if self.obs_noise else self._observe_clean)
        self._post = mx.compile(self._advance)
        mem = {k: np.array(v) for k, v in reset_memory(n).items()}
        ids = np.arange(n)
        if self.train:
            self._begin(mem, ids, self._sample_specs(n))
        else:
            g = self._grasps[0]
            self._idle = EpisodeSpec(0, L_TASK, 0, np.array([1.0, 0.0, 0.0, 0.0]), 0,
                                     CENTRE + g.object_in_wrist[0, :3], g.C_R[0].copy())  # fmt: skip
            self._begin(mem, ids, [self._idle] * n)
        self._observe_all(mem)

    # -------------------------------------------------------------- views
    @property
    def xi(self) -> np.ndarray:
        """(N, 12) float32: the context of each world, DexGoEnv.context() then its object's shape_features."""
        return np.concatenate((self.env.context(), self._shape[self.env.object_ids]), -1).astype(np.float32)

    def obs_history(self) -> mx.array:
        """(N, 141): the policy input, the current observation (DexGoTask.flatten_history is the identity)."""
        return self.hist

    def replay_fields(self) -> dict:
        """{record field: (per-world shape, dtype)} of step()'s record."""
        f32, b = np.float32, np.bool_
        return {"x": ((rw.STATE_DIM,), f32), "x1": ((rw.STATE_DIM,), f32), "u": ((NUM_ACTIONS,), f32),
                "action": ((NUM_ACTIONS,), f32), "m": ((MEM_DIM,), f32), "hist": ((OBS_DIM,), f32),
                "contact": ((NUM_CONTACTS,), f32), "pulse": ((3,), f32), "xi": ((XI_DIM,), f32), "reward": ((), f32),
                "terminated": ((), b), "done": ((), b), "valid": ((), b)}  # fmt: skip

    # -------------------------------------------------------------- compiled MLX parts of a step
    def _observe(self, x, mem, obj, key):
        return self.task.actor_obs(x, mem, mx.take(self.task.points, obj, axis=0), key)

    def _observe_clean(self, x, mem, obj):
        return self.task.actor_obs(x, mem, mx.take(self.task.points, obj, axis=0))

    def _advance(self, mem, action, cmd1, contact):
        return self.task.advance(mem, action, cmd1, contact), self.task.executed(action, cmd1)

    def _observe_all(self, mem: dict, x: np.ndarray | None = None) -> None:
        """Hand the NumPy memory to MLX (fresh arrays) and observe the current states x (default: read now)."""
        self._mem_np = mem
        self.mem = {k: mx.array(v) for k, v in mem.items()}
        xm = mx.array(rw.pack_state(self.env.state()) if x is None else x)
        obj = mx.array(self.env.object_ids.astype(np.int32))
        if self.obs_noise:
            self.key, k = mx.random.split(self.key)
            self.hist = self._obs(xm, self.mem, obj, k)
        else:
            self.hist = self._obs(xm, self.mem, obj)

    def _copy_memory(self) -> dict:
        return {k: v.copy() for k, v in self._mem_np.items()}

    # -------------------------------------------------------------- goals and episodes
    def _set_goals(self, mem: dict, ids: np.ndarray, task, target, G_p, G_R, sigma, anchor) -> None:
        """Start goals in worlds ids (one row each): the memory's goal fields, the width (None: the curriculum's for
        the task, EVAL_SIGMA in eval) and level snapshots, the anchor; the success counters cleared."""
        ids, task, target = np.asarray(ids, np.int64), np.asarray(task, np.int64), np.asarray(target, np.int64)
        obj = self.env.object_ids[ids]
        if sigma is None:
            sigma = [self.curriculum.width(t) for t in task] if self.train else np.full(len(ids), EVAL_SIGMA)
        self.goal_task[ids], self.goal_target[ids] = task, target
        self.goal_G_p[ids], self.goal_G_R[ids] = G_p, G_R
        self.goal_level[ids] = self.curriculum.level[task] if self.train else -1
        for c in (self.goal_age, self.succ, self.succ1, self.ok_default, self.ok_relaxed):
            c[ids] = 0
        self.tol_hit[ids] = False
        oiw = np.stack([self._grasps[o].object_in_wrist[t] for o, t in zip(obj, target)])
        mem["G_p"][ids], mem["G_R"][ids] = G_p, G_R
        mem["C_p"][ids] = oiw[:, :3]
        mem["C_R"][ids] = np.stack([self._grasps[o].C_R[t] for o, t in zip(obj, target)])
        mem["q_goal"][ids] = np.stack([self._grasps[o].finger_q[t] for o, t in zip(obj, target)])
        mem["sigma"][ids] = sigma
        mem["task"][ids] = np.eye(NUM_TASKS, dtype=np.float32)[task]
        mem["obj"][ids] = obj
        mem["anchor"][ids] = anchor

    def _begin(self, mem: dict, ids: np.ndarray, specs: list[EpisodeSpec]) -> None:
        """Reset worlds ids into the episodes specs (the start grasp, the wrist at the workspace centre) and write their
        memory rows: a fresh episode and its first goal, anchored at the reset state's pC."""
        ids = np.asarray(ids, np.int64)
        k = len(ids)
        if k == 0:
            return
        obj = np.array([s.obj for s in specs], np.int64)
        start = np.array([s.start for s in specs], np.int64)
        g = [self._grasps[o] for o in obj]
        env = self.env
        env.reset(ids, obj, np.broadcast_to(CENTRE, (k, 3)), np.stack([s.wrist_quat for s in specs]),
                  np.stack([gi.finger_q[s] for gi, s in zip(g, start)]),
                  np.stack([gi.object_in_wrist[s] for gi, s in zip(g, start)]),
                  np.stack([gi.finger_cmd[s] for gi, s in zip(g, start)]))  # fmt: skip
        st = env.state()
        x = rw.pack_state({key: v[ids] for key, v in st.items()})
        for w, s in zip(ids, specs):
            self.specs[w] = s
        self.age[ids] = 0
        self.episode_goals[ids] = 0
        self.relaxed_hit[ids] = False
        mem["cmd"][ids] = st["finger_cmd"][ids]
        mem["contact"][ids] = st["contact"][ids]
        for key in ("a1", "a2", "no_contact", "age"):
            mem[key][ids] = 0
        self._set_goals(mem, ids, [s.task for s in specs], [s.target for s in specs],
                        np.stack([s.G_p for s in specs]), np.stack([s.G_R for s in specs]), None, x[:, 40:43])  # fmt: skip

    def _sample_specs(self, n: int) -> list[EpisodeSpec]:
        """n training episodes: tasks from one curriculum draw (a task feasible for no object is redrawn, up to
        MAX_REDRAWS times, then L), each object uniformly among those the task is feasible for."""
        if n == 0:
            return []
        draws = self.curriculum.sample(n * (1 + MAX_REDRAWS), self.rng).reshape(n, -1)
        specs = []
        for row in draws:
            t = next((int(t) for t in row if len(self._task_objects[t])), L_TASK)
            objs = self._task_objects[t]
            specs.append(self.sampler.episode(int(objs[self.rng.integers(len(objs))]), t, self.rng))
        return specs

    def _chain(self, mem: dict, ids: np.ndarray, x1: np.ndarray) -> None:
        """The next goals of worlds ids, which reached theirs on x1: from the reached target grasp and G*."""
        draws = self.curriculum.sample(len(ids) * (1 + MAX_REDRAWS), self.rng).reshape(len(ids), -1)
        tasks, targets, G_p, G_R = [], [], [], []
        for w, row in zip(ids, draws):
            obj, start = int(self.env.object_ids[w]), int(self.goal_target[w])
            t = next((int(t) for t in row if self.sampler.has_target(obj, t)[start]), L_TASK)
            target, gp, gr = self.sampler.next_goal(obj, start, self.goal_G_p[w].copy(), self.goal_G_R[w].copy(), t,
                                                    self.rng)  # fmt: skip
            tasks.append(t)
            targets.append(target)
            G_p.append(gp)
            G_R.append(gr)
        self._set_goals(mem, ids, tasks, targets, np.stack(G_p), np.stack(G_R), None, x1[ids, 40:43])

    def start_episodes(self, ids, specs: list[EpisodeSpec]) -> None:
        """Start specs[i] in world ids[i] now (a running episode there is abandoned without an outcome). Eval mode
        queues the specs beyond len(ids): a world whose episode ends takes the next, and idles once none is left.
        Train mode (a test hook) takes exactly one spec per id."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        specs = list(specs)
        if len(specs) < len(ids) or (self.train and len(specs) != len(ids)):
            raise ValueError(f"{len(specs)} specs for {len(ids)} worlds")
        if len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= self.N)):
            raise ValueError(f"world ids must be distinct and in 0..{self.N - 1}")
        for s in specs:
            if not (0 <= s.obj < len(self.objects) and 0 <= s.task < NUM_TASKS
                    and 0 <= s.start < self.sampler.num_grasps(s.obj) and 0 <= s.target < self.sampler.num_grasps(s.obj)):  # fmt: skip
                raise ValueError(f"spec {s} does not index this environment's objects, tasks and grasps")
        mem = self._copy_memory()
        self._begin(mem, ids, specs[: len(ids)])
        self.active[ids] = True
        self.queue.extend(specs[len(ids) :])
        self._observe_all(mem)

    def restart_episodes(self) -> None:
        """Train mode: every world starts a new episode drawn from the curriculum as it is now (after its
        load_state_dict, e.g. a resumed run's: the episodes drawn at construction came from a fresh curriculum); the
        running episodes are abandoned without an outcome."""
        if not self.train:
            raise ValueError("restart_episodes is for train mode (eval episodes are given: start_episodes)")
        mem = self._copy_memory()
        self._begin(mem, np.arange(self.N), self._sample_specs(self.N))
        self._observe_all(mem)

    def set_goals(self, ids, task, target, G_p, G_R, sigma=None) -> None:
        """Replace the goals of worlds ids (a test and debugging hook): task (index or name, one or per world), the
        target grasp (index into the world's object's grasps), G* (G_p (3,), G_R (3, 3), or per world); sigma None:
        the curriculum's width (EVAL_SIGMA in eval). Clears the success counters and anchors at the current pC."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        k = len(ids)
        task = np.broadcast_to([task_index(t) for t in np.atleast_1d(task)], (k,))
        target = np.broadcast_to(np.asarray(target, np.int64), (k,))
        G_p = np.broadcast_to(np.asarray(G_p, np.float64), (k, 3)).copy()
        G_R = np.broadcast_to(np.asarray(G_R, np.float64), (k, 3, 3)).copy()
        sigma = None if sigma is None else np.broadcast_to(np.asarray(sigma, np.float64), (k,))
        mem = self._copy_memory()
        x = rw.pack_state(self.env.state())
        self._set_goals(mem, ids, task, target, G_p, G_R, sigma, x[ids, 40:43])
        self._observe_all(mem, x)

    # -------------------------------------------------------------- control
    def step(self, action) -> tuple[dict, dict]:
        """One control step of every world with actions (N, 26) (clipped to [-1, 1]); returns (record, info)."""
        env, N = self.env, self.N
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        if a.shape != (N, NUM_ACTIONS):
            raise ValueError(f"action shape {a.shape}, expected {(N, NUM_ACTIONS)}")
        # 1. before the step
        s0 = env.state()
        x, xi, active = rw.pack_state(s0), self.xi, self.active.copy()
        mem0, m0 = self.mem, self._mem_np
        m_rec, hist0 = _flatten_np(m0), np.array(self.hist)
        RW0 = nprot.quat_to_mat(s0["wrist_quat"])
        # 2-3. physics, instability
        s1 = env.step(a)
        x1, contact = rw.pack_state(s1), s1["contact"]
        causes = env.unstable_causes()
        causes["nonfinite"] = causes["nonfinite"] | ~np.isfinite(x).all(-1) | ~np.isfinite(x1).all(-1)
        unstable = np.logical_or.reduce(list(causes.values()))
        self.age += 1  # this step counts: age is the episode's steps taken, goal_age the goal's
        self.goal_age += 1
        self.step_counter += 1
        # 4. the step on x1 against the pre-step goal
        with np.errstate(invalid="ignore", over="ignore"):
            nc1 = rw.no_contact_np(m0["no_contact"], contact)
            drop = rw.drop_np(x1, m0["anchor"], m0["C_p"], nc1)
            r, _, E = rw.reward_np(x1, m0, m0["sigma"], a, m0["a1"], m0["a2"], contact, s1["finger_tau"], drop,
                                   wide=self.goal_kernel_wide, torque_weight=self.torque_weight,
                                   drop_penalty=self.drop_penalty)  # fmt: skip
            self.succ = np.where(E < m0["sigma"], self.succ + 1, 0)
            self.succ1 = np.where(E < TOLERANCE, self.succ1 + 1, 0)
            if not self.train:
                ok_d, ok_r = (rw.eval_ok_np(x1, m0, contact, c) for c in ("default", "relaxed"))
                self.ok_default = np.where(ok_d, self.ok_default + 1, 0)
                self.ok_relaxed = np.where(ok_r, self.ok_relaxed + 1, 0)
        # 5. terminations; a terminated step credits no success (at sigma, at tolerance, or in eval)
        terminated = drop | unstable
        timeout = self.age >= self.max_steps
        self.tol_hit |= (self.succ1 >= rw.SUCCESS_STEPS) & ~terminated
        if self.train:
            reached = (self.succ >= rw.SUCCESS_STEPS) & ~terminated
            done = terminated | timeout
        else:
            reached = (self.ok_default >= rw.SUCCESS_STEPS) & ~terminated
            self.relaxed_hit |= (self.ok_relaxed >= rw.SUCCESS_STEPS) & ~terminated
            done = terminated | ((timeout | reached) & active)  # idle worlds restart only when they break
        reached &= active
        valid = ~unstable & np.isfinite(r) & active
        # 6. memory
        nxt, u = self._post(mem0, mx.array(a), mx.array(s1["finger_cmd"].astype(np.float32)),
                            mx.array(contact.astype(np.float32)))  # fmt: skip
        mx.eval(nxt, u)
        mem = {k: np.array(v) for k, v in nxt.items()}  # copies: the edits below never reach MLX's arrays
        # 7. goals reached
        hit = np.flatnonzero(reached)
        self.episode_goals[hit] += 1
        if self.train:
            for w in hit:
                self.curriculum.report(self.goal_task[w], self.goal_level[w], True, self.tol_hit[w])
            chain = hit[~done[hit]]
            if len(chain):
                self._chain(mem, chain, x1)
        # 8. ended episodes
        ended = np.flatnonzero(done)
        scored = ended[active[ended]]
        dropped = drop & ~unstable
        info = {"ended": len(scored), "reward": float(r[valid].mean()) if valid.any() else math.nan,
                "unstable": int((unstable & active).sum()), "goals": len(hit),
                "unstable_causes": {k: int((v & active).sum()) for k, v in causes.items()}}  # fmt: skip
        if len(scored):
            info.update(episode_goals=self.episode_goals[scored].copy(), episode_len=self.age[scored].copy(),
                        drops=dropped[scored], episode_unstable=unstable[scored])  # fmt: skip
        if self.train:
            for w in ended:
                if unstable[w] or reached[w]:  # not scored / its goal's success was reported in 7
                    continue
                if dropped[w] or self.goal_age[w] >= MIN_SCORED_GOAL:
                    self.curriculum.report(self.goal_task[w], self.goal_level[w], False, self.tol_hit[w])
            self._begin(mem, ended, self._sample_specs(len(ended)))
        else:
            info["finished"] = [{"spec": self.specs[w], "success_default": bool(reached[w]),
                                 "success_relaxed": bool(self.relaxed_hit[w]), "drop": bool(dropped[w]),
                                 "unstable": bool(unstable[w]), "steps": int(self.age[w])} for w in scored]  # fmt: skip
            specs = []
            for w in ended:
                self.active[w] = bool(self.queue)
                specs.append(self.queue.popleft() if self.queue else self._idle)
            self._begin(mem, ended, specs)
        # 9. the post-reset observation
        self._observe_all(mem, rw.pack_state(env.state()) if len(ended) else x1)
        # 10. the record
        rec = {"x": x, "x1": x1, "u": np.array(u), "action": a, "m": m_rec, "hist": hist0,
               "contact": contact.astype(np.float32),
               "pulse": np.einsum("nji,nj->ni", RW0, s1["pulse"]).astype(np.float32), "xi": xi,
               "reward": r.astype(np.float32), "terminated": terminated, "done": done, "valid": valid}  # fmt: skip
        return rec, info
