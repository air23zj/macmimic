"""The batched hand environment: mujoco.batch physics, the reorient events (supermimic_mlx.dex.events) and the MLX task
model (supermimic_mlx.dex.mdp), stepped in mjlab's order (see mdp's docstring).

One control step for every world:
    targets = controller(actions); ctrl = targets - encoder bias
    2 substeps of 10 ms (stage NONE: derived fields stay one substep stale, as mjlab's events and sensors see them)
    x1, contact labels (sensors), actuator forces
    terminated (cage counter before this step's update), timed out, reward, memory (controller, cage)
    interval push (events), resets of finished worlds, goal-command update, observation, 3-frame history
It returns one replay record per world: the pre-step state, memory, auxiliary data and observation history, the
action / targets / executed controls, x1, the push (state after the push - x1), contacts, reward and episode flags.
States are in the palm frame (mdp's convention); the palm's world pose comes from the mocap root of the hand.
"""

from __future__ import annotations

import dataclasses
import os

import mlx.core as mx
import numpy as np
from mujoco.batch import Batch

from . import scene as S
from .events import ReorientEvents, ReorientEventsCfg
from .learner import flatten_aux, flatten_memory
from .mdp import RELEASE_DR_INDEX, REORIENT_50HZ, ReorientTask, random_rotations


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(q.shape[:-1] + (3, 3))  # fmt: skip


class DexEnv:
    def __init__(self, num_envs: int, seed: int = 0, randomize: bool = True, max_common_steps: int = 20064,
                 nthread: int | None = None, exact_com: bool = False, task_cfg=REORIENT_50HZ,
                 release_layout: bool = False, stagger_starts: bool = False, task: str = "hand2-reorient",
                 engine: str = "mujoco", engine_args: dict | None = None, options=None, stale_push: bool = True,
                 substeps: int = 1, edit=None):  # fmt: skip
        """engine: "mujoco", or for cross-engine evaluation "superdex" / "warp" / "kamino" (docs/engine_ab.md; engine_args go to its
        batch); options: other solver options of the scene (scene.MujocoOptions); stale_push: ReorientEventsCfg's;
        substeps: split every physics step in this many; edit(model): change the compiled model.
        release_layout: the simulator context and critic frame of the released checkpoints (Dex-Supermimic's first
        commit): per-geom friction + gains (106), and only the mass, damping and size DR ratios in the frame (162);
        otherwise upstream HEAD's six DR summary ratios + gains (46) and the full frame (165)."""
        self.N = num_envs
        self.rng = np.random.default_rng(seed)
        self.task_name = task
        self.model = S.build_model(task, options=options, exact_com=exact_com)
        m = self.model
        self.decimation = S.REORIENT_DECIMATION
        task_cfg = dataclasses.replace(task_cfg, cage_up_axis=S.SETUPS[task].cage_up_axis)
        self.task = ReorientTask(m, task_cfg, decimation=self.decimation)
        self.decimation *= substeps
        m.opt.timestep /= substeps
        if edit is not None:
            edit(m)
        nthread = nthread if nthread is not None else int(os.environ.get("SIM_THREADS", os.cpu_count() or 8))
        if engine == "mujoco":
            self.batch = Batch(m, num_envs, nthread=min(nthread, max(1, num_envs // 8)))
        elif engine == "superdex":
            from .sdx import HandSdxBatch

            self.batch = HandSdxBatch(m, num_envs, nthread=min(nthread, num_envs), **(engine_args or {}))
        elif engine == "warp":
            from .warp import HandWarpBatch

            self.batch = HandWarpBatch(m, num_envs, **(engine_args or {}))
        elif engine == "kamino":
            from .kamino import HandKaminoBatch

            self.batch = HandKaminoBatch(m, num_envs, **(engine_args or {}))
        else:
            raise ValueError(engine)
        b = self.batch
        self.qpos, self.qvel, self.ctrl = b.bind("qpos"), b.bind("qvel"), b.bind("ctrl")
        self.sensordata, self.actuator_force = b.bind("sensordata"), b.bind("actuator_force")
        self.mocap_pos, self.mocap_quat = b.bind("mocap_pos"), b.bind("mocap_quat")
        self.events = ReorientEvents(m, b, num_envs, self.rng, ReorientEventsCfg(control_hz=50, max_common_steps=max_common_steps,
                                                                              stale_push_velocity=stale_push),
                                     randomize=randomize, task=task)  # fmt: skip
        self.events.startup()
        cj = m.joint("object/cube_freejoint")
        self.cube_q, self.cube_d = int(m.jnt_qposadr[cj.id]), int(m.jnt_dofadr[cj.id])
        self.qadr, self.dadr = self.task.qadr, self.task.dadr
        self.release_layout = release_layout
        # startup simulator context: (N, 46), or (N, 106) in the release layout
        self.xi = (self.events.release_context() if release_layout else self.events.context()).astype(np.float32)
        if release_layout:
            self.task.dr_index = RELEASE_DR_INDEX
        self.bias = self.events.encoder_bias().astype(np.float32)
        self.dr = self.events.summary_ratios().astype(np.float32)
        self.xi_mx, self.bias_mx = mx.array(self.xi), mx.array(self.bias)
        self.step_counter = 0
        # each world's time limit; stagger_starts: the first episodes end at U{1..max} steps instead (later ones at the
        # full length), so episode ages spread out instead of every world timing out together (own generator: the
        # events' draws stay as without it)
        L = self.task.max_episode_length
        self.limit = (np.random.default_rng(seed + 7).integers(1, L + 1, num_envs) if stagger_starts
                      else np.full(num_envs, L, np.int64))
        self.key = mx.random.key(seed + 99)
        self._post = mx.compile(self._post_physics)
        self._obs = mx.compile(self._observe)
        self.mem = None
        self.reset_all()

    # -------------------------------------------------------------- state
    def palm_pose(self):
        return self.mocap_pos[:, 0].astype(np.float32).copy(), _quat_to_mat(self.mocap_quat[:, 0]).astype(np.float32)

    def state(self) -> np.ndarray:
        """(N, 58) palm-frame states."""
        pp, pR = self.palm_pose()
        q, qd = self.qpos[:, self.qadr], self.qvel[:, self.dadr]
        cp, cq = self.qpos[:, self.cube_q : self.cube_q + 3], self.qpos[:, self.cube_q + 3 : self.cube_q + 7]
        Rc = _quat_to_mat(cq)
        v_w, w_b = self.qvel[:, self.cube_d : self.cube_d + 3], self.qvel[:, self.cube_d + 3 : self.cube_d + 6]
        RpT = np.swapaxes(pR, -1, -2)
        p = np.einsum("nij,nj->ni", RpT, cp - pp)
        R = RpT @ Rc
        v = np.einsum("nij,nj->ni", RpT, v_w)
        w = np.einsum("nij,nj->ni", R, w_b)  # body-frame angular velocity -> palm frame
        return np.concatenate((q, qd, p, R.reshape(-1, 9), v, w), -1).astype(np.float32)

    def aux(self) -> dict:
        pp, pR = self.palm_pose()
        ev = self.events
        return dict(palm_p=mx.array(pp), palm_R=mx.array(pR), pert_dir=mx.array(ev.pert_dir.astype(np.float32)),
                    pert_vel=mx.array(ev.pert_vel.astype(np.float32)), env_origin=mx.zeros((self.N, 3)), dr=mx.array(self.dr))  # fmt: skip

    def _new_goals(self, n: int) -> mx.array:
        self.key, k = mx.random.split(self.key)
        return mx.matmul(self.task.tag_R_palm, random_rotations(n, k))  # uniform in the tag frame, stored in the palm frame

    # -------------------------------------------------------------- compiled MLX parts of a step
    def _post_physics(self, x1, mem, aux, action, target, contact, tau):
        r, cage = self.task.reward(x1, mem, aux, action, contact, tau, target=target)
        term = self.task.terminated(mem)
        nxt = self.task.advance_controller(mem, action, target)
        nxt["cage"] = cage
        return r, term, nxt

    def _observe(self, x, mem, aux, goals, key):
        mem = self.task.command_update(x[..., 43:52].reshape(-1, 3, 3), mem, goals)
        obs = self.task.observation(x, mem, aux)
        return mem, obs, self.task.noisy_observation(obs, key)

    # -------------------------------------------------------------- episodes
    def reset_all(self) -> None:
        self.events.reset(np.arange(self.N))
        self.mem = self.task.reset_memory(self.N, self._new_goals(self.N))
        x = mx.array(self.state())
        self.key, k = mx.random.split(self.key)
        self.mem, _, o = self._obs(x, self.mem, self.aux(), self._new_goals(self.N), k)
        self.hist = mx.repeat(o[:, None], self.task.cfg.history, 1)

    def obs_history(self) -> mx.array:
        return self.hist

    def step(self, action: mx.array) -> dict:
        """One control step of every world with raw actions (N, 20) in [-1, 1]; returns the replay record."""
        task, ev, N = self.task, self.events, self.N
        x = mx.array(self.state())
        aux0, mem0, hist0 = self.aux(), self.mem, self.hist
        target = task.controller(action, mem0["c1"], mem0["age"])
        u = target - self.bias_mx
        mx.eval(u)
        self.ctrl[:] = np.array(u)
        self.batch.step(nstep=self.decimation)  # stage NONE
        self.step_counter += 1
        x1_np = self.state()
        contact = task.contacts_from_sensors(self.sensordata)
        tau = self.actuator_force.astype(np.float32)
        x1 = mx.array(x1_np)
        r, term, mem = self._post(x1, mem0, aux0, action, target, mx.array(contact), mx.array(tau))
        age = np.array(mem["age"])
        term_np = np.array(term)
        timeout = age >= self.limit
        push = ev.disturbance(self.step_counter, age)
        x2_np = self.state()
        valid = np.isfinite(x1_np).all(-1) & np.isfinite(x2_np).all(-1)
        done = term_np | timeout | ~valid
        rec = dict(x=np.array(x), x1=x1_np, push=np.where(done[:, None], 0.0, x2_np - x1_np).astype(np.float32),
                   u=np.array(u), c=np.array(target), action=np.array(action), m=np.array(flatten_memory(mem0)),
                   aux=np.array(flatten_aux(aux0)), hist=np.array(hist0), contact=contact, reward=np.array(r),
                   terminated=term_np, done=done, valid=valid)  # fmt: skip
        ids = np.nonzero(done)[0]
        info = {"ended": len(ids), "reward": float(np.nanmean(rec["reward"]))}
        if len(ids):
            count = np.array(mem["count"])
            info["curriculum"] = ev.curriculum.update(count[ids], age[ids], term_np[ids])
            info["episode_goals"], info["episode_len"], info["drops"] = count[ids], age[ids], term_np[ids]
            ev.reset(ids)
            self.limit[ids] = task.max_episode_length
            fresh = task.reset_memory(len(ids), self._new_goals(len(ids)))
            sel = mx.array(done)
            mem = {k: mx.where(sel.reshape((-1,) + (1,) * (v.ndim - 1)), _scatter(fresh[k], ids, v), v) for k, v in mem.items() if k in fresh}
        xn = mx.array(self.state())
        self.key, k = mx.random.split(self.key)
        self.mem, _, o = self._obs(xn, mem, self.aux(), self._new_goals(N), k)
        hist = mx.concatenate((hist0[:, 1:], o[:, None]), 1)
        if len(ids):  # a fresh episode's history starts as copies of its first observation (mjlab CircularBuffer)
            fill = mx.repeat(o[:, None], task.cfg.history, 1)
            hist = mx.where(mx.array(done)[:, None, None], fill, hist)
        self.hist = hist
        return rec, info


def _scatter(rows: mx.array, ids: np.ndarray, like: mx.array) -> mx.array:
    """An array shaped like `like` with `rows` at `ids` (the other rows are don't-care)."""
    full = np.zeros(like.shape, np.float32)
    full[ids] = np.array(rows)
    return mx.array(full)
