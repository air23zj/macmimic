"""SuperDex Physics backend for the hand scenes (github.com/facebookresearch/project_superdex), for cross-engine
evaluation of the same policy on the same episodes. Not meant for training.

The hand and the cube are built from the *compiled MuJoCo model*, not from the URDF: link frames, masses, inertias,
joint axes, ranges, armature, PD gains and torque limits are the task's, and the colliders are the task's own (its
capsules, and the convex hulls MuJoCo collides its collision meshes as), so what differs between the engines is the
contact model, the friction model and the integrator. Per-world randomized fields (``Batch.expand``) are honoured by
building every world from its own values; ``geom_solref`` / ``geom_solimp`` have no counterpart in a penalty engine.

Differences that remain:
- the hand's palm is fixed at the scene's origin and gravity is rotated instead (the palm only moves at resets);
- the actuators follow MuJoCo's law and discretization (implicitfast: PD torque from the state before the substep,
  clamped to the force limit, damping implicit): a joint force plus a damping-only pose controller. SuperDex's own
  pose controller is implicit in the stiffness too, which at 10 ms substeps moves the light fingers visibly
  differently (0.1 rad in a step response), and its saturation is smooth;
- the terrain is left out: a dropped cube falls freely until the task's cage ends the episode;
- ``sensordata`` and ``actuator_force`` stay zero, so the task's contact and torque reward terms are not meaningful.

``HandSdxBatch`` has the part of ``mujoco.batch.Batch`` the hand environment uses. One scene per world, the worlds
spread over single-threaded worker processes, as in supermimic_mlx.sdx.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import shared_memory
from multiprocessing.connection import Client, Listener

import numpy as np

# what a world is built from, of the (per-world) model fields
FIELDS = ("geom_size", "geom_friction", "body_mass", "body_inertia", "body_ipos", "dof_armature", "actuator_gainprm", "actuator_biasprm")
# contact: SuperDex's defaults; "tight": friction builds up over 1 mm/s of sliding instead of 10; "stiff": also a 1 mm
# contact layer instead of 10 mm (see docs/engine_ab.md)
CONTACT = {
    "default": {},
    "tight": dict(friction_falloff_vel=0.001),
    "stiff": dict(penalty_smoothing_half_distance=0.0005, penalty_threshold_default=0.0005, friction_falloff_vel=0.001),
}  # fmt: skip
# Newton iterations per substep: SuperDex's default of 4 stops before friction saturates, and a pinch then holds 1.1 to
# 1.5 times what mu allows (the reported forces do not balance); converged solves slip where they should
MAX_ITER = 100
MESH_EDGE = 0.004  # largest edge of the contact surfaces [m]: contact is integrated at points of the surface triangles
SDF_VOXEL = 0.001


def quat_mat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])  # fmt: skip


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def surface(m, g: int, size: np.ndarray, edge: float):
    """Watertight triangle mesh of a collision geom in its body's frame, typical edges at most ``edge``: the box split
    evenly, the round and mesh geoms as a sphere grid projected onto their convex hull (no sliver triangles, which
    SuperDex rejects; sharp hull edges are rounded off by a fraction of ``edge``)."""
    import mujoco
    import trimesh

    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        s = trimesh.creation.box(extents=2 * size)
        v, f = trimesh.remesh.subdivide_to_size(s.vertices, s.faces, edge, max_iter=20)
    else:
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:  # along the geom's z
            r, h = float(size[0]), float(size[1])
            ball = trimesh.creation.icosphere(subdivisions=3, radius=r).vertices
            pts = np.concatenate((ball + [0, 0, h], ball - [0, 0, h]))
        elif t == mujoco.mjtGeom.mjGEOM_MESH:  # MuJoCo collides the convex hull
            i = m.geom_dataid[g]
            a, n = m.mesh_vertadr[i], m.mesh_vertnum[i]
            pts = np.array(m.mesh_vert[a : a + n], dtype=np.float64)
        else:
            raise ValueError(f"geom type {t}")
        from scipy.spatial import ConvexHull

        c = (pts.min(0) + pts.max(0)) / 2
        half = (pts.max(0) - pts.min(0)) / 2
        eq = ConvexHull(pts - c).equations  # n x + d <= 0
        level = 3
        while True:
            ico = trimesh.creation.icosphere(subdivisions=level, radius=1.0)
            d = ico.vertices * half  # directions spread with the geom's proportions
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            nd = d @ eq[:, :3].T
            v = d * np.where(nd > 1e-9, -eq[:, 3] / np.maximum(nd, 1e-9), np.inf).min(-1)[:, None] + c
            f = ico.faces
            e = np.linalg.norm(v[f] - v[np.roll(f, 1, -1)], axis=-1)
            if np.median(e) <= edge * 0.75 or level == 5:
                break
            level += 1
    v = np.asarray(v) @ quat_mat(m.geom_quat[g]).T + m.geom_pos[g]
    s = trimesh.Trimesh(v, f, process=True)
    s.merge_vertices()
    if s.volume < 0:
        s.invert()
    return s


def set_iterations(scene, max_iter: int):
    sp = scene.get_solver_params()
    nl = sp.non_linear_solver
    nl.max_iter = max_iter
    sp.non_linear_solver = nl
    scene.set_solver_params(sp)


class _HandWorld:
    """The hand (palm fixed at the origin) and the cube in one SuperDex scene, in the palm's frame."""

    def __init__(self, sdp, m, fields: dict, dt: float, contact: str, shapes: dict, edge: float, max_iter: int = MAX_ITER):
        import mujoco

        self.sdp, self.m, self.dt = sdp, m, dt
        self.scene = sdp.create_scene("hand")
        set_iterations(self.scene, max_iter)
        self.kw = CONTACT[contact]
        fget = lambda k: fields.get(k, getattr(m, k))  # noqa: E731
        size, fric, mass, inertia, ipos = (fget(k) for k in FIELDS[:5])
        arm, gain, bias = (fget(k) for k in FIELDS[5:])
        palm = next(b for b in range(m.nbody) if m.body(b).name.endswith("palm_link"))
        self.cube_body = next(b for b in range(m.nbody) if m.body(b).name.startswith("object/"))
        cube_geom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == self.cube_body and m.geom_contype[g])
        self.cube_geom = cube_geom
        # links: the palm's subtree without the massless / fixed rig frames on it (mount, tag)
        links = [palm] + [b for b in range(palm + 1, m.nbody) if "finger" in m.body(b).name]
        lid = {b: i for i, b in enumerate(links)}
        self.link_body = links

        def inertia_of(b):
            R = quat_mat(m.body_iquat[b])
            I = R @ np.diag(inertia[b]) @ R.T
            return sdp.Real6(I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2])

        def shape_of(g):
            key = (g, tuple(np.round(size[g], 7)))
            if key not in shapes:
                s = surface(m, g, size[g], edge)
                shapes[key] = sdp.create_tri_mesh_shape(s.vertices.astype(np.float32).ravel(), s.faces.astype(np.int32).ravel())
            return shapes[key]

        cp = lambda mu: sdp.ContactParams(coulomb_friction_coefficient=float(mu), **self.kw)  # noqa: E731
        # sdr.create_bot would ignore these in-memory shapes (it loads shape files only), hence the physics-level actor
        L, J = [], []
        self.link_geom, self.qlinks, kps, gains = [], [], [], []
        for b in links:
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
            assert len(gs) <= 1, "one collider per body"
            self.link_geom.append(gs[0] if gs else -1)
            root = b == palm
            j = m.body_jntadr[b] if m.body_jntnum[b] else -1
            kw = dict(name=m.body(b).name.split("/")[-1], parent_link=-1 if root else lid[m.body_parentid[b]], mass=max(float(mass[b]), 1e-6),
                      center_of_mass=sdp.Real3(*map(float, ipos[b])), moment_of_inertia=inertia_of(b))  # fmt: skip
            if gs:
                kw.update(shape=shape_of(gs[0]), contact=cp(fric[gs[0], 0]), collider_type=sdp.ColliderType.SDF)
            L.append(sdp.ArticulatedLinkParams(**kw))
            q = (1.0, 0.0, 0.0, 0.0) if root else m.body_quat[b]
            pos = (0.0, 0.0, 0.0) if root else m.body_pos[b]
            jkw = dict(name=f"j{b}", parent_link_from_joint=sdp.TransformRT(sdp.Quaternion(*map(float, (q[1], q[2], q[3], q[0]))),
                                                                          sdp.Real3(*map(float, pos))))  # fmt: skip
            if j >= 0:
                d = m.jnt_dofadr[j]
                a = next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == j)
                kp, kd, lim = float(gain[a, 0]), float(-bias[a, 2]), float(m.actuator_forcerange[a, 1])
                jkw.update(type=sdp.ArticulatedJointType.REVOLUTE, axis=sdp.Real3(*map(float, m.jnt_axis[j])), inertia=float(arm[d]),
                           min_limit=sdp.Real3(*map(float, m.jnt_range[j, 0] * m.jnt_axis[j])),
                           max_limit=sdp.Real3(*map(float, m.jnt_range[j, 1] * m.jnt_axis[j])))  # fmt: skip
                self.qlinks.append((int(m.jnt_qposadr[j]), int(d), a))
                kps.append((len(L) - 1, sdp.PoseTrackingParams(stiffness=0.0, damping=kd)))
                gains.append((kp, kd, lim))
            else:
                jkw["type"] = sdp.ArticulatedJointType.HARD
            J.append(sdp.ArticulatedJointParams(**jkw))
        self.act = self.scene.create_articulated_actor(name="hand", links=L, joints=J)
        self.nd = self.act.get_num_dofs()
        assert self.nd == len(self.qlinks), (self.nd, len(self.qlinks))
        self.qa, self.da, self.ua = (np.array(x) for x in zip(*self.qlinks))
        self.kp, self.kd, self.lim = np.array(gains).T
        self.kps, self.nlinks = kps, len(links)
        self._damping(np.ones(len(kps), bool), add=True)
        self.link_actors = [self.scene.get_actor(h) for h in self.act.get_nested_link_actors()]
        # hand self-collision as MuJoCo filters it: none within a weld group or between a group and its parent group
        No = sdp.IncludeNestedActors.NO
        wp = m.body_weldid
        par = lambda b: wp[m.body_parentid[wp[b]]]  # noqa: E731
        for i, bi in enumerate(links):
            for k in range(i):
                bk = links[k]
                if self.link_geom[i] < 0 or self.link_geom[k] < 0:
                    continue
                adj = wp[bi] == wp[bk] or par(bi) == wp[bk] or par(bk) == wp[bi]
                fixed_parent = wp[bk] == wp[palm] and par(bi) == wp[palm]
                self.scene.enable_actor_contact_symmetric(self.link_actors[i].get_handle(), self.link_actors[k].get_handle(),
                                                          not (adj or fixed_parent), No)  # fmt: skip
        c = self.cube_body
        self.com = np.array(ipos[c], dtype=np.float64)
        self.cube = self.scene.create_rigid_actor(
            name="cube", shape=shape_of(cube_geom), collider_type=sdp.ColliderType.BOX, mass=float(mass[c]), contact=cp(fric[cube_geom, 0]),
            center_of_mass=sdp.Real3(*map(float, self.com)), moment_of_inertia=inertia_of(c),
            world_from_local=sdp.TransformRT(sdp.Real3(0.0, 0.1, 0.0)))  # fmt: skip
        # friction of a hand-cube pair, by MuJoCo's rule (geom_priority, else the maximum)
        for a, g in zip(self.link_actors, self.link_geom):
            if g >= 0:
                pg, pc_ = m.geom_priority[g], m.geom_priority[cube_geom]
                mu = max(fric[g, 0], fric[cube_geom, 0]) if pg == pc_ else (fric[g, 0] if pg > pc_ else fric[cube_geom, 0])
                self.scene.set_contact_pair_params_override(a.get_handle(), self.cube.get_handle(),
                                                            sdp.ContactPairParamsOverride(coulomb_friction_coefficient=float(mu)))  # fmt: skip
        self.pose, self.vel = sdp.DynamicArrayReal(self.nd), sdp.DynamicArrayReal(self.nd)
        self.dofs = np.arange(self.nd, dtype=np.int32)
        self.act.set_articulated_target_velocity(np.zeros(self.nd, dtype=np.float32))
        self.pp, self.pq, self.R = np.zeros(3), np.array([1.0, 0, 0, 0]), np.eye(3)
        self.handle_geom = {}
        for a, g in zip(self.link_actors, self.link_geom):
            if g >= 0:
                self.handle_geom[self._hid(a.get_handle())] = g
        self.cube_hid = self._hid(self.cube.get_handle())
        self.query = None
        self.mj = mujoco

    @staticmethod
    def _hid(h):
        return hash(h)

    def _damping(self, free: np.ndarray, add: bool = False):
        """The damping-only pose controller, on for the unclamped actuators."""
        pc = self.sdp.PoseControllerParams(self.nlinks)
        jt = pc.joint_tracking
        for (i, k), on in zip(self.kps, free):
            if on:
                jt[i] = k
        pc.joint_tracking = jt
        (self.act.add_articulated_pose_controller if add else self.act.set_articulated_pose_controller_params)(pc)
        self.free = free

    def set_palm(self, pos, quat):
        self.pp, self.pq = np.array(pos), np.array(quat)
        self.R = quat_mat(quat)
        self.scene.set_gravity(list(map(float, self.R.T @ self.m.opt.gravity)))

    def set_state(self, qpos, qvel):
        sdp = self.sdp
        self.act.set_articulated_pose_from_joints(qpos[self.qa].astype(np.float32))
        self.act.set_articulated_joint_velocities(qvel[self.da].astype(np.float32))
        self.act.set_articulated_target_velocity(np.zeros(self.nd, dtype=np.float32))
        cq, cv = -7, -6
        p = self.R.T @ (qpos[cq : cq + 3] - self.pp)
        q = quat_mul(quat_conj(self.pq), qpos[cq + 3 :])
        q /= np.linalg.norm(q)
        self.cube.set_root_transform(sdp.TransformRT(sdp.Quaternion(*map(float, (q[1], q[2], q[3], q[0]))), sdp.Real3(*map(float, p))))
        Rc = quat_mat(q)
        w = Rc @ qvel[cv + 3 :]
        v = self.R.T @ qvel[cv : cv + 3] + np.cross(w, Rc @ self.com)
        self.cube.set_velocity(sdp.Real3(*map(float, v)), sdp.Real3(*map(float, w)))

    def step(self, ctrl, xfrc, nstep: int):
        u = ctrl[self.ua]
        if np.any(xfrc):  # world force at the COM
            f = self.R.T @ xfrc[:3]
            t = self.R.T @ xfrc[3:]
            self.cube.set_external_forces_on_dofs([0, 1, 2, 3, 4, 5], list(map(float, np.concatenate((f, t)))))
        else:
            self.cube.clear_external_forces()
        for _ in range(nstep):
            self.act.get_articulated_pose(self.pose)
            self.act.get_articulated_joint_velocities(self.vel)
            q, damp = np.array(self.pose, dtype=np.float64), self.kd * np.array(self.vel, dtype=np.float64)
            raw = self.kp * (u - q) - damp
            free = np.abs(raw) < self.lim  # a clamped actuator has no damping derivative in MuJoCo
            if not np.array_equal(free, self.free):
                self._damping(free)
            tau = np.clip(raw, -self.lim, self.lim)
            self.act.set_external_forces_on_dofs(self.dofs, np.where(free, tau + damp, tau).astype(np.float32))
            self.scene.step(self.dt)

    def get_state(self, qpos, qvel):
        self.act.get_articulated_pose(self.pose)
        self.act.get_articulated_joint_velocities(self.vel)
        qpos[self.qa], qvel[self.da] = np.array(self.pose), np.array(self.vel)
        T = self.cube.get_root_transform()
        q = np.array(T.rotation.tolist(), dtype=np.float64)[[3, 0, 1, 2]]
        q /= np.linalg.norm(q)
        w = np.array(list(self.cube.get_angular_velocity()), dtype=np.float64)
        Rc = quat_mat(q)
        v = np.array(list(self.cube.get_linear_velocity()), dtype=np.float64) - np.cross(w, Rc @ self.com)
        qpos[-7:-4] = self.pp + self.R @ np.array(list(T.translation), dtype=np.float64)
        qpos[-4:] = quat_mul(self.pq, q)
        qvel[-6:-3] = self.R @ v
        qvel[-3:] = Rc.T @ w

    def contacts(self, force, slip):
        """Normal force of every hand geom on the cube [N] and the sliding speed there (normal-force weighted) [m/s]."""
        force[:], slip[:] = 0.0, 0.0
        for c in self.cube.get_contact_points_world():
            a, b = self._hid(c.actor_a), self._hid(c.actor_b)
            g = self.handle_geom.get(b if a == self.cube_hid else a)
            if g is None:
                continue
            n, f = np.array(list(c.normal)), np.array(list(c.force))
            fn = abs(float(n @ f))
            dv = np.array(list(c.point_velocity_a)) - np.array(list(c.point_velocity_b))
            force[g] += fn
            slip[g] += fn * float(np.linalg.norm(dv - n * (n @ dv)))
        slip[force > 0] /= force[force > 0]


def _worker(cfg: dict, conn):
    os.environ.setdefault("SUPERDEX_PRECISION", "fp32")
    import superdex.physics as sdp

    sdp.initialize(num_worker_threads=0)
    shms = {k: shared_memory.SharedMemory(name=n, track=False) for k, (n, _) in cfg["shm"].items()}
    arr = {k: np.ndarray(tuple(sh), dtype=np.float64, buffer=shms[k].buf) for k, (_, sh) in cfg["shm"].items()}
    ids, worlds, shapes = cfg["ids"], [], {}
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg[0] == "quit":
            return
        if msg[0] == "build":
            with open(msg[1], "rb") as f:
                m, fields = pickle.load(f)
            worlds = [_HandWorld(sdp, m, {k: v[i] for k, v in fields.items()}, cfg["dt"], cfg["contact"], shapes, cfg["edge"], cfg["max_iter"])
                      for i in ids]  # fmt: skip
        elif msg[0] in ("step", "set"):
            dirty = msg[2]
            for w, i in zip(worlds, ids):
                if dirty[i]:
                    w.set_palm(arr["mocap_pos"][i, 0], arr["mocap_quat"][i, 0])
                    w.set_state(arr["qpos"][i], arr["qvel"][i])
                if msg[0] == "step":
                    if msg[3] and w.query is None:  # available after the next step
                        w.query = w.cube.register_query(sdp.QueryType.CONTACT_POINTS)
                    w.step(arr["ctrl"][i], arr["xfrc_applied"][i, w.cube_body], msg[1])
                    w.get_state(arr["qpos"][i], arr["qvel"][i])
                    if msg[3]:
                        w.contacts(arr["contact_force"][i], arr["contact_slip"][i])
        conn.send("ok")


class HandSdxBatch:
    """The ``mujoco.batch.Batch`` surface the hand environment uses, on SuperDex worker processes."""

    def __init__(self, model, nsim: int, nthread: int = 0, contact: str = "default", edge: float = MESH_EDGE, track_contacts: bool = False,
                 max_iter: int = MAX_ITER):
        self.model, self.nsim, self.track_contacts = model, nsim, track_contacts
        m = model
        assert m.jnt_qposadr[-1] == m.nq - 7, "the cube's free joint is the last"
        nw = max(1, min(nthread or os.cpu_count() or 8, nsim))
        shapes = {"qpos": (nsim, m.nq), "qvel": (nsim, m.nv), "ctrl": (nsim, m.nu), "mocap_pos": (nsim, m.nmocap, 3),
                  "mocap_quat": (nsim, m.nmocap, 4), "xfrc_applied": (nsim, m.nbody, 6), "contact_force": (nsim, m.ngeom),
                  "contact_slip": (nsim, m.ngeom)}  # fmt: skip
        self._shm = {k: shared_memory.SharedMemory(create=True, size=int(np.prod(s)) * 8) for k, s in shapes.items()}
        self.arr = {k: np.ndarray(s, dtype=np.float64, buffer=self._shm[k].buf) for k, s in shapes.items()}
        for a in self.arr.values():
            a[:] = 0.0
        self.arr["mocap_quat"][..., 0] = 1.0
        self.arr["sensordata"], self.arr["actuator_force"] = np.zeros((nsim, m.nsensordata)), np.zeros((nsim, m.nu))
        self._fields, self._built = {}, False
        self._last = None
        self._dir = tempfile.mkdtemp(prefix="sdx_")
        addr, authkey = os.path.join(self._dir, "sock"), os.urandom(16)
        listener = Listener(addr, family="AF_UNIX", authkey=authkey)
        env = dict(os.environ, SDX_AUTHKEY=authkey.hex(), OMP_NUM_THREADS="1")
        shm = {k: (self._shm[k].name, shapes[k]) for k in shapes}
        self.procs = []
        for r in range(nw):
            cfg = dict(rank=r, ids=list(range(r, nsim, nw)), shm=shm, dt=float(m.opt.timestep), addr=addr, contact=contact, edge=edge,
                       max_iter=max_iter)
            self.procs.append(subprocess.Popen([sys.executable, "-m", "supermimic_mlx.dex.sdx", json.dumps(cfg)], env=env))
        by_rank = {}
        for _ in range(nw):
            c = listener.accept()
            by_rank[c.recv()] = c
        listener.close()
        self.conns = [by_rank[r] for r in range(nw)]
        for c in self.conns:
            assert c.recv() == "ready"
        self.qpos, self.qvel = self.arr["qpos"], self.arr["qvel"]

    def bind(self, name: str) -> np.ndarray:
        return self.arr[name]

    def expand(self, name: str) -> np.ndarray:
        if name not in self._fields:
            self._fields[name] = np.repeat(np.array(getattr(self.model, name))[None], self.nsim, 0)
        return self._fields[name]

    def expanded(self, name: str):
        return self._fields.get(name)

    def set_const(self):
        pass

    def reset(self, ids=None, keyframe=-1, stage=None):
        ids = np.arange(self.nsim) if ids is None else np.asarray(ids)
        self.qpos[ids], self.qvel[ids] = self.model.qpos0, 0.0
        self.arr["ctrl"][ids] = 0.0
        self.arr["xfrc_applied"][ids] = 0.0

    def _state(self):
        return np.concatenate([self.arr[k].reshape(self.nsim, -1) for k in ("qpos", "qvel", "mocap_pos", "mocap_quat")], -1)

    def _dirty(self):
        s = self._state()
        return np.ones(self.nsim, bool) if self._last is None else ~(s == self._last).all(-1)

    def _build(self):
        path = os.path.join(self._dir, "model.pkl")
        with open(path, "wb") as f:
            pickle.dump((self.model, {k: v for k, v in self._fields.items() if k in FIELDS}), f)
        self._call("build", path)
        self._built = True

    def step(self, ids=None, nstep: int = 1, stage=None):
        assert ids is None
        if not self._built:
            self._build()
        self._call("step", nstep, self._dirty(), self.track_contacts)
        self._last = self._state()

    def forward(self, ids=None, stage=None):
        if not self._built:
            self._build()
        self._call("set", 0, self._dirty())
        self._last = self._state()

    def _call(self, *msg):
        for c in self.conns:
            c.send(msg)
        for c in self.conns:
            assert c.recv() == "ok"

    def close(self):
        for c in self.conns:
            try:
                c.send(("quit",))
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
        for s in self._shm.values():
            s.unlink()  # the arrays may outlive the batch: the mappings go with them
        self._shm = {}
        shutil.rmtree(self._dir, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


if __name__ == "__main__":  # worker process
    _cfg = json.loads(sys.argv[1])
    _conn = Client(_cfg["addr"], family="AF_UNIX", authkey=bytes.fromhex(os.environ["SDX_AUTHKEY"]))
    _conn.send(_cfg["rank"])
    _worker(_cfg, _conn)
