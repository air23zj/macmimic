"""Newton Kamino backend for the hand scenes: hard contacts with exact Coulomb cones (an NCP solved by ADMM, GPU), the
independent reference of the cross-engine evaluation (docs/engine_ab.md). Newton's MuJoCo solver is MuJoCo Warp
(supermimic_mlx.dex.warp) and its XPBD solver barely holds a pinch, so this is the Newton solver worth comparing.

Built from the compiled MuJoCo model like supermimic_mlx.dex.sdx: same masses, joints, armature, capsules and convex
hulls, MuJoCo's actuator law; the palm is fixed at the origin and gravity rotated. No domain randomization, no terrain;
``sensordata`` and ``actuator_force`` stay zero. Contacts are rigid: the task's soft solref / solimp have no counterpart.
Needs newton (its own environment)."""

from __future__ import annotations

import numpy as np

from .sdx import quat_conj, quat_mat, quat_mul


class HandKaminoBatch:
    def __init__(self, model, nsim: int, nthread: int = 0, max_iterations: int = 200):
        import mujoco
        import newton
        import warp as wp

        wp.config.quiet = True
        self.wp, self.newton, self.m, self.nsim = wp, newton, model, nsim
        m = self.model = model
        self.dt = float(m.opt.timestep)
        xf = lambda p, q: wp.transform(wp.vec3(*map(float, p)), wp.quat(*map(float, (q[1], q[2], q[3], q[0]))))  # noqa: E731
        palm = next(b for b in range(m.nbody) if m.body(b).name.endswith("palm_link"))
        self.cube_body = cube = next(b for b in range(m.nbody) if m.body(b).name.startswith("object/"))
        gcube = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == cube and m.geom_contype[g])
        links = [b for b in range(palm + 1, m.nbody) if "finger" in m.body(b).name and m.body_jntnum[b]]
        one = newton.ModelBuilder()
        lid, joints, self.geom_of_shape, shapes, owner = {palm: -1}, [], [], [], []

        def inertia(b):
            R = quat_mat(m.body_iquat[b])
            return R @ np.diag(m.body_inertia[b]) @ R.T

        def geom(g, body, mu):
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=float(mu), restitution=0.0)
            T = xf(m.geom_pos[g], m.geom_quat[g])
            s = m.geom_size[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                i = one.add_shape_capsule(body, xform=T, radius=float(s[0]), half_height=float(s[1]), cfg=cfg)
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                i = one.add_shape_box(body, xform=T, hx=float(s[0]), hy=float(s[1]), hz=float(s[2]), cfg=cfg)
            else:
                from scipy.spatial import ConvexHull

                k = m.geom_dataid[g]
                v = np.array(m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]], dtype=np.float64)
                h = ConvexHull(v)
                ix = np.full(len(v), -1)
                ix[h.vertices] = np.arange(len(h.vertices))
                f = ix[h.simplices]
                p = v[h.vertices]
                flip = np.einsum("ij,ij->i", np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), h.equations[:, :3]) < 0
                f[flip] = f[flip][:, ::-1]
                i = one.add_shape_convex_hull(body, xform=T, mesh=newton.Mesh(p.astype(np.float32), f.astype(np.int32).ravel()), cfg=cfg)
            shapes.append((i, g))

        # nominal hand-cube friction by MuJoCo's rule is the hand's (geom_priority): every shape gets it
        mu = next((float(m.geom_friction[g, 0]) for g in range(m.ngeom) if m.geom_bodyid[g] == palm and m.geom_contype[g]), 1.0)
        qa, da, ua, gains = [], [], [], []
        for b in links:
            # the welded tip sensor is part of its link
            group = [c for c in range(m.nbody) if m.body_weldid[c] == b]
            M = sum(m.body_mass[c] for c in group)
            com = sum(m.body_mass[c] * (m.body_ipos[c] if c == b else m.body_pos[c] + quat_mat(m.body_quat[c]) @ m.body_ipos[c]) for c in group) / M
            I = np.zeros((3, 3))
            for c in group:
                Rc = np.eye(3) if c == b else quat_mat(m.body_quat[c])
                r = (m.body_ipos[c] if c == b else m.body_pos[c] + Rc @ m.body_ipos[c]) - com
                I += Rc @ inertia(c) @ Rc.T + m.body_mass[c] * (r @ r * np.eye(3) - np.outer(r, r))
                assert c == b or (np.allclose(m.body_pos[c], 0) and np.allclose(m.body_quat[c], [1, 0, 0, 0]))
            i = lid[b] = one.add_link(mass=float(M), com=wp.vec3(*map(float, com)), inertia=wp.mat33(*map(float, I.ravel())), lock_inertia=True)
            j = m.body_jntadr[b]
            d = m.jnt_dofadr[j]
            a = next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == j)
            kp, kd, lim = float(m.actuator_gainprm[a, 0]), float(-m.actuator_biasprm[a, 2]), float(m.actuator_forcerange[a, 1])
            joints.append(one.add_joint_revolute(lid[m.body_parentid[b]], i, parent_xform=xf(m.body_pos[b], m.body_quat[b]),
                                                 axis=wp.vec3(*map(float, m.jnt_axis[j])), armature=float(m.dof_armature[d]), damping=kd,
                                                 limit_lower=float(m.jnt_range[j, 0]), limit_upper=float(m.jnt_range[j, 1])))  # fmt: skip
            qa.append(m.jnt_qposadr[j]), da.append(d), ua.append(a), gains.append((kp, kd, lim))
            for c in group:
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] == c and m.geom_contype[g]:
                        geom(g, i, mu), owner.append(b)
        one.add_articulation(joints)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == palm and m.geom_contype[g]:
                geom(g, -1, mu), owner.append(palm)
        I = inertia(cube)
        c = one.add_link(mass=float(m.body_mass[cube]), com=wp.vec3(*map(float, m.body_ipos[cube])), inertia=wp.mat33(*map(float, I.ravel())), lock_inertia=True)
        one.add_articulation([one.add_joint_free(c)])
        geom(gcube, c, mu), owner.append(cube)
        # MuJoCo's filter: not between a body and its parent (palm: every finger's first link has no collider here)
        par = lambda b: m.body_weldid[m.body_parentid[b]]  # noqa: E731
        for x in range(len(shapes)):
            for y in range(x):
                bx, by = owner[x], owner[y]
                if bx != by and cube not in (bx, by) and (by == (palm if par(bx) == m.body_weldid[palm] else par(bx)) or
                                                          bx == (palm if par(by) == m.body_weldid[palm] else par(by))):  # fmt: skip
                    one.add_shape_collision_filter_pair(shapes[x][0], shapes[y][0])
        self.qa, self.da, self.ua = np.array(qa), np.array(da), np.array(ua)
        self.kp, self.kd, self.lim = np.array(gains).T
        self.com = np.array(m.body_ipos[cube])
        b = newton.ModelBuilder()
        for _ in range(nsim):
            b.add_world(one)
        self.model_n = b.finalize()
        cfg = newton.solvers.SolverKamino.Config()
        cfg.padmm = type(newton.solvers.SolverKamino.Config().padmm or _padmm())(max_iterations=max_iterations)
        self.solver = newton.solvers.SolverKamino(self.model_n, cfg)
        self.s0, self.s1, self.ctl = self.model_n.state(), self.model_n.state(), self.model_n.control()
        self.pipe = newton.CollisionPipeline(self.model_n)
        self.contacts = self.pipe.contacts()
        self.nb = one.body_count
        self.jq, self.jqd = self.model_n.joint_q.numpy().reshape(nsim, -1), self.model_n.joint_qd.numpy().reshape(nsim, -1)
        assert self.jq.shape[1] == 27 and self.jqd.shape[1] == 26, (self.jq.shape, self.jqd.shape)
        D = {k: np.shape(getattr(mujoco.MjData(m), k)) for k in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "xfrc_applied", "sensordata", "actuator_force")}
        self.arr = {k: np.zeros((nsim,) + s) for k, s in D.items()}
        self.arr["mocap_quat"][..., 0] = 1.0
        self._last = self.graph = None
        self.qpos, self.qvel = self.arr["qpos"], self.arr["qvel"]
        self.free = np.ones((nsim, 20), bool)

    def bind(self, name):
        return self.arr[name]

    def expand(self, name):
        raise NotImplementedError("the Kamino hand has no per-world fields")

    def expanded(self, name):
        return None

    def reset(self, ids=None, keyframe=-1, stage=None):
        ids = np.arange(self.nsim) if ids is None else np.asarray(ids)
        self.arr["qpos"][ids] = self.m.qpos0
        for k in ("qvel", "ctrl", "xfrc_applied"):
            self.arr[k][ids] = 0.0

    def _state(self):
        return np.concatenate([self.arr[k].reshape(self.nsim, -1) for k in ("qpos", "qvel", "mocap_pos", "mocap_quat")], -1)

    def _push(self, dirty):
        wp = self.wp
        qp, qv, P, Q = (self.arr[k] for k in ("qpos", "qvel", "mocap_pos", "mocap_quat"))
        g = self.model_n.gravity.numpy()
        for i in np.flatnonzero(dirty):
            R = quat_mat(Q[i, 0])
            g[i] = R.T @ self.m.opt.gravity
            self.jq[i, :20], self.jqd[i, :20] = qp[i, self.qa], qv[i, self.da]
            q = quat_mul(quat_conj(Q[i, 0]), qp[i, -4:])
            q /= np.linalg.norm(q)
            Rc = quat_mat(q)
            w = Rc @ qv[i, -3:]
            self.jq[i, 20:23], self.jq[i, 23:27] = R.T @ (qp[i, -7:-4] - P[i, 0]), q[[1, 2, 3, 0]]
            self.jqd[i, 20:23], self.jqd[i, 23:26] = R.T @ qv[i, -6:-3] + np.cross(w, Rc @ self.com), w
        self.model_n.gravity.assign(g)
        self.solver.notify_model_changed(self.newton.ModelFlags.MODEL_PROPERTIES)
        # poses of the reset worlds only; the others keep their state and the solver its warm start
        s = self.s0
        mask = np.concatenate((dirty, [False]))
        jq, jqd = wp.array(self.jq.ravel().astype(np.float32)), wp.array(self.jqd.ravel().astype(np.float32))
        s.joint_q.assign(jq), s.joint_qd.assign(jqd)
        bq, bqd = s.body_q.numpy(), s.body_qd.numpy()
        self.newton.eval_fk(self.model_n, jq, jqd, s)
        self.solver.reset(s, world_mask=wp.array(mask, dtype=wp.bool), flags=0)
        self.newton.eval_fk(self.model_n, jq, jqd, s)
        nq, nqd = s.body_q.numpy(), s.body_qd.numpy()
        keep = np.repeat(~dirty, self.nb)
        nq[keep], nqd[keep] = bq[keep], bqd[keep]
        s.body_q.assign(nq), s.body_qd.assign(nqd)

    def step(self, ids=None, nstep: int = 1, stage=None):
        assert ids is None
        st = self._state()
        dirty = np.ones(self.nsim, bool) if self._last is None else ~(st == self._last).all(-1)
        if dirty.any():
            self._push(dirty)
        self._jq0, self._jqd0 = self.jq.copy(), self.jqd.copy()
        qp, qv, P, Q = (self.arr[k] for k in ("qpos", "qvel", "mocap_pos", "mocap_quat"))
        u = self.arr["ctrl"][:, self.ua]
        F = self.arr["xfrc_applied"][:, self.cube_body]
        for _ in range(nstep):
            q, v = self.jq[:, :20].astype(np.float64), self.jqd[:, :20].astype(np.float64)
            raw = self.kp * (u - q) - self.kd * v
            free = np.abs(raw) < self.lim  # a clamped actuator has no damping derivative in MuJoCo
            if not np.array_equal(free, self.free):
                damp = self.model_n.joint_damping.numpy().reshape(self.nsim, -1)
                damp[:, :20] = np.where(free, self.kd, 1e-7)  # not 0: that would change the joint's kind
                self.model_n.joint_damping.assign(damp.ravel())
                self.solver.notify_model_changed(self.newton.ModelFlags.JOINT_DOF_PROPERTIES)
                self.free = free
            tau = np.clip(raw, -self.lim, self.lim) + free * self.kd * v
            f = np.zeros_like(self.jqd)
            f[:, :20] = tau
            self.ctl.joint_f.assign(f.ravel())
            self.s0.clear_forces()
            if F.any():
                w = np.zeros((self.nsim * self.nb, 6), np.float32)
                for i in np.flatnonzero(F.any(-1)):
                    R = quat_mat(Q[i, 0])
                    w[(i + 1) * self.nb - 1] = np.concatenate((R.T @ F[i, :3], R.T @ F[i, 3:]))
                self.s0.body_f.assign(w)
            if self.graph is None:
                self._substep()  # the first one allocates and compiles
                with self.wp.ScopedCapture() as c:
                    self._substep()
                self.graph = c.graph
                self._restore()
            self.wp.capture_launch(self.graph)
            self.jq[:], self.jqd[:] = self.s0.joint_q.numpy().reshape(self.jq.shape), self.s0.joint_qd.numpy().reshape(self.jqd.shape)
        qp[:, self.qa], qv[:, self.da] = self.jq[:, :20], self.jqd[:, :20]
        for i in range(self.nsim):
            R = quat_mat(Q[i, 0])
            q = self.jq[i, [26, 23, 24, 25]].astype(np.float64)
            q /= np.linalg.norm(q)
            Rc, w = quat_mat(q), self.jqd[i, 23:26].astype(np.float64)
            qp[i, -7:-4], qp[i, -4:] = P[i, 0] + R @ self.jq[i, 20:23], quat_mul(Q[i, 0], q)
            qv[i, -6:-3], qv[i, -3:] = R @ (self.jqd[i, 20:23] - np.cross(w, Rc @ self.com)), Rc.T @ w
        self._last = self._state()

    def _substep(self):
        """One substep in place (s0 -> s1 -> s0), so that one graph serves every substep."""
        self.pipe.collide(self.s0, self.contacts)
        self.solver.step(self.s0, self.s1, self.ctl, self.contacts, self.dt)
        self.newton.eval_ik(self.model_n, self.s1, self.s1.joint_q, self.s1.joint_qd)
        for k in ("body_q", "body_qd", "joint_q", "joint_qd"):
            self.wp.copy(getattr(self.s0, k), getattr(self.s1, k))

    def _restore(self):
        """Back to the start of the step after the graph was captured."""
        self.jq[:], self.jqd[:] = self._jq0, self._jqd0
        self._push(np.ones(self.nsim, bool))

    def forward(self, ids=None, stage=None):
        pass

    def close(self):
        pass


def _padmm():
    from newton._src.solvers.kamino.config import PADMMSolverConfig

    return PADMMSolverConfig()
