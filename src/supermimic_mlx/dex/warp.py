"""MuJoCo Warp backend for the hand scenes (GPU; the rigid-body solver Newton's SolverMuJoCo runs), for cross-engine
evaluation and speed measurements. ``HandWarpBatch`` has the part of ``mujoco.batch.Batch`` the hand environment uses;
states cross the bus every call, so it is a correctness tool: tools/engine_speed.py times the engine itself.

Needs mujoco-warp (its own environment: it pins another mujoco version than this repository; docs/engine_ab.md)."""

from __future__ import annotations

import numpy as np

STATE = ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "xfrc_applied")
SKIP = ("body_simple", "dof_simplenum")  # MuJoCo Warp has no simple-body shortcut
DERIVED = ("body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0")
CONST_INPUTS = ("body_mass", "body_inertia", "body_ipos", "dof_armature")


class HandWarpBatch:
    def __init__(self, model, nsim: int, nthread: int = 0, nconmax: int = 64, njmax: int = 256):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        wp.config.quiet = True
        self.wp, self.mjw, self.model, self.nsim = wp, mjw, model, nsim
        self.m = mjw.put_model(model)
        self.d = mjw.put_data(model, mujoco.MjData(model), nworld=nsim, nconmax=nconmax, njmax=njmax)
        self.arr = {k: getattr(self.d, k).numpy().astype(np.float64).reshape((nsim,) + np.shape(getattr(mujoco.MjData(model), k)))
                    for k in STATE + ("sensordata", "actuator_force")}  # fmt: skip
        self._sent = {k: None for k in STATE}
        self._fields, self._graph, self._warm = {}, {}, np.zeros(nsim, bool)
        self.overflow = False

    def bind(self, name: str) -> np.ndarray:
        return self.arr[name]

    def expand(self, name: str) -> np.ndarray:
        if name not in self._fields:
            self._fields[name] = np.repeat(np.array(getattr(self.model, name))[None], self.nsim, 0)
        return self._fields[name]

    def expanded(self, name: str):
        return self._fields.get(name)

    def set_const(self):
        """Send the per-world model fields, then MuJoCo Warp's mj_setConst."""
        wp = self.wp
        for k, v in self._fields.items():
            if k in SKIP:
                continue
            old = getattr(self.m, k)
            new = wp.array(v.astype(np.float32).reshape((self.nsim,) + old.numpy().shape[1:]), dtype=old.dtype, device=old.device)
            setattr(self.m, k, new)
        if any(k in self._fields for k in CONST_INPUTS):
            for k in DERIVED:  # sized for one world by put_model: set_const would write one world's values for all
                old = getattr(self.m, k)
                if old.shape[0] == 1:
                    setattr(self.m, k, wp.array(np.repeat(old.numpy(), self.nsim, 0), dtype=old.dtype, device=old.device))
            self.mjw.set_const(self.m, self.d)
        self._graph = {}

    def reset(self, ids=None, keyframe=-1, stage=None):
        ids = np.arange(self.nsim) if ids is None else np.asarray(ids)
        self.arr["qpos"][ids] = self.model.qpos0
        for k in ("qvel", "ctrl", "xfrc_applied"):
            self.arr[k][ids] = 0.0
        self._warm[ids] = True

    def _push(self):
        for k in STATE:
            if self._sent[k] is None or not np.array_equal(self._sent[k], self.arr[k]):
                a = getattr(self.d, k)
                a.assign(self.arr[k].astype(np.float32).reshape(a.numpy().shape))
                self._sent[k] = self.arr[k].copy()
        if self._warm.any():  # a reset clears the solver's warm start
            w = self.d.qacc_warmstart.numpy()
            w[self._warm] = 0.0
            self.d.qacc_warmstart.assign(w)
            self._warm[:] = False

    def step(self, ids=None, nstep: int = 1, stage=None):
        assert ids is None
        self._push()
        if nstep not in self._graph:
            with self.wp.ScopedCapture() as c:
                for _ in range(nstep):
                    self.mjw.step(self.m, self.d)
            self._graph[nstep] = c.graph
        self.wp.capture_launch(self._graph[nstep])
        for k in ("qpos", "qvel", "sensordata", "actuator_force"):
            self.arr[k][:] = getattr(self.d, k).numpy().reshape(self.arr[k].shape)
        for k in ("qpos", "qvel"):
            self._sent[k] = self.arr[k].copy()
        n = int(self.d.nacon.numpy()[0])
        self.overflow |= n > self.d.naconmax or int(self.d.nefc.numpy().max()) > self.d.njmax

    def forward(self, ids=None, stage=None):
        self._push()

    def close(self):
        pass
