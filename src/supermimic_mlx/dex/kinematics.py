"""Differentiable forward kinematics of a fixed-base hand in MLX, in the palm frame.

The palm (the entity's root under its mocap body) only moves at resets, so every task quantity that depends on the
joints (cage box, fingertips, tip velocities, the wrist tag) is computed in the palm frame and mapped to the world
with the palm pose of the episode. Follows mj_kinematics: body frame = parent frame * (pos, quat), then each hinge
rotates the body about its axis through the joint anchor. Bodies at the same depth (the five fingers' links) are
computed together, one vectorized step per tree level; velocities follow the same recursion.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mujoco
import numpy as np

from .. import hw
from ..rotations import T, mm3, mv3, quat_to_mat

_ANALYTIC_VJP = [False]

# One thread per sample walks the bodies in tree order (parents first), the same recursion as _forward_rec: body frame
# = parent frame * (pos, rot), then the hinge rotates the body about its axis through the joint anchor.
_FK_SOURCE = """
    uint i = thread_position_in_grid.x;
    if (i >= (uint)q_shape[0]) return;
    uint o3 = i * N * 3, o9 = i * N * 9;
    for (int k = 0; k < 3; ++k) { P[o3 + k] = 0.0f; /*VEL_ROOT*/ }
    for (int k = 0; k < 9; ++k) R[o9 + k] = (k % 4 == 0) ? 1.0f : 0.0f;
    for (int b = 1; b < N; ++b) {
        int p = parent[b];
        float Rp[9], pp[3], Q[9], Rb0[9], Rb[9], t[3], c[3], a[3];
        for (int k = 0; k < 9; ++k) { Rp[k] = R[o9 + p * 9 + k]; Q[k] = rot[b * 9 + k]; }
        for (int k = 0; k < 3; ++k) { pp[k] = P[o3 + p * 3 + k]; t[k] = pos[b * 3 + k]; c[k] = anc[b * 3 + k]; a[k] = axis[b * 3 + k]; }
        for (int r = 0; r < 3; ++r)
            for (int col = 0; col < 3; ++col)
                Rb0[r * 3 + col] = Rp[r * 3] * Q[col] + Rp[r * 3 + 1] * Q[3 + col] + Rp[r * 3 + 2] * Q[6 + col];
        float aw[3], Ra[3];
        for (int r = 0; r < 3; ++r) {
            aw[r] = pp[r] + Rp[r * 3] * t[0] + Rp[r * 3 + 1] * t[1] + Rp[r * 3 + 2] * t[2]
                  + Rb0[r * 3] * c[0] + Rb0[r * 3 + 1] * c[1] + Rb0[r * 3 + 2] * c[2];
            Ra[r] = Rb0[r * 3] * a[0] + Rb0[r * 3 + 1] * a[1] + Rb0[r * 3 + 2] * a[2];
        }
        int j = jnt[b];
        float th = j < NJ ? q[i * NJ + j] : 0.0f;
        float cs = metal::precise::cos(th), sn = metal::precise::sin(th);
        // Rb = cs Rb0 + (1 - cs) (Rb0 a) a^T + sn Rb0 [a]x
        float K[9] = {0.0f, -a[2], a[1], a[2], 0.0f, -a[0], -a[1], a[0], 0.0f};
        for (int r = 0; r < 3; ++r)
            for (int col = 0; col < 3; ++col)
                Rb[r * 3 + col] = cs * Rb0[r * 3 + col] + (1.0f - cs) * Ra[r] * a[col]
                                + sn * (Rb0[r * 3] * K[col] + Rb0[r * 3 + 1] * K[3 + col] + Rb0[r * 3 + 2] * K[6 + col]);
        float pb[3];
        for (int r = 0; r < 3; ++r) pb[r] = aw[r] - (Rb[r * 3] * c[0] + Rb[r * 3 + 1] * c[1] + Rb[r * 3 + 2] * c[2]);
        for (int k = 0; k < 9; ++k) R[o9 + b * 9 + k] = Rb[k];
        for (int k = 0; k < 3; ++k) P[o3 + b * 3 + k] = pb[k];
        /*VEL_BODY*/
    }
"""
_FK_VEL_ROOT = "V[o3 + k] = 0.0f; W[o3 + k] = 0.0f;"
_FK_VEL_BODY = """{
            float thd = j < NJ ? qd[i * NJ + j] : 0.0f;
            float wp[3], vp[3], ax[3], d1[3], d2[3];
            for (int k = 0; k < 3; ++k) {
                wp[k] = W[o3 + p * 3 + k]; vp[k] = V[o3 + p * 3 + k];
                ax[k] = Ra[k] * thd; d1[k] = pb[k] - pp[k]; d2[k] = pb[k] - aw[k];
            }
            W[o3 + b * 3 + 0] = wp[0] + ax[0];
            W[o3 + b * 3 + 1] = wp[1] + ax[1];
            W[o3 + b * 3 + 2] = wp[2] + ax[2];
            V[o3 + b * 3 + 0] = vp[0] + (wp[1] * d1[2] - wp[2] * d1[1]) + (ax[1] * d2[2] - ax[2] * d2[1]);
            V[o3 + b * 3 + 1] = vp[1] + (wp[2] * d1[0] - wp[0] * d1[2]) + (ax[2] * d2[0] - ax[0] * d2[2]);
            V[o3 + b * 3 + 2] = vp[2] + (wp[0] * d1[1] - wp[1] * d1[0]) + (ax[0] * d2[1] - ax[1] * d2[0]);
        }"""
_FK_KERNELS = {}
# the same source as a CUDA kernel body: the uint type, the thread index and the precise trigonometry differ from Metal
_FK_CUDA = (("(uint)", "(unsigned int)"), ("uint ", "unsigned int "), ("thread_position_in_grid.x", "cooperative_groups::this_grid().thread_rank()"),
            ("metal::precise::cos", "cosf"), ("metal::precise::sin", "sinf"))  # fmt: skip


def _fk_kernel(vel: bool):
    if vel not in _FK_KERNELS:
        names = ["q", "qd", "parent", "jnt", "axis", "anc", "pos", "rot"] if vel else ["q", "parent", "jnt", "axis", "anc", "pos", "rot"]
        src = _FK_SOURCE.replace("/*VEL_ROOT*/", _FK_VEL_ROOT if vel else "").replace("/*VEL_BODY*/", _FK_VEL_BODY if vel else "")
        make = mx.fast.metal_kernel
        if hw.is_cuda():
            make = mx.fast.cuda_kernel
            for metal, cuda in _FK_CUDA:
                src = src.replace(metal, cuda)
        _FK_KERNELS[vel] = make(name=f"hand_fk_{int(vel)}", input_names=names,
                                output_names=["P", "R", "V", "W"] if vel else ["P", "R"], source=src)  # fmt: skip
    return _FK_KERNELS[vel]


def set_analytic_vjp(on: bool) -> None:
    """HandKinematics.forward with the closed-form gradient (HandKinematics._vjp) instead of autodiff through the
    level recursion: the same forward values, the gradient equal to float rounding, far fewer kernels."""
    _ANALYTIC_VJP[0] = bool(on)


def analytic_vjp() -> bool:
    return _ANALYTIC_VJP[0]


def _cross(a: mx.array, b: mx.array) -> mx.array:
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return mx.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), -1)


def _rodrigues(axis: mx.array, angle: mx.array) -> mx.array:
    """Rotations about per-body unit axes (n, 3) by angles (..., n)."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c, s = mx.cos(angle), mx.sin(angle)
    C = 1 - c
    m = mx.stack((c + x * x * C, x * y * C - z * s, x * z * C + y * s,
                  y * x * C + z * s, c + y * y * C, y * z * C - x * s,
                  z * x * C - y * s, z * y * C + x * s, c + z * z * C), -1)  # fmt: skip
    return m.reshape(angle.shape + (3, 3))


def _rotate_about(Rb: mx.array, axis: mx.array, skew: mx.array, angle: mx.array) -> mx.array:
    """Rb @ rot(axis, angle) for frames Rb (..., n, 3, 3), per-body unit axes (n, 3) with their cross-product matrices
    skew (n, 3, 3), angles (..., n): Rodrigues' formula expanded, c Rb + (1 - c) (Rb a) a^T + s Rb [a]x, elementwise
    multiply-adds that mx.compile fuses (no stacked rotation matrix in between)."""
    c, s = mx.cos(angle)[..., None, None], mx.sin(angle)[..., None, None]
    return c * Rb + (1 - c) * (mv3(Rb, axis)[..., :, None] * axis[:, None, :]) + s * mm3(Rb, skew)


@dataclass
class HandFK:
    """Body positions P (..., n, 3) and rotations R (..., n, 3, 3) in the palm frame; with joint velocities also
    the bodies' linear (origin) and angular velocities V, W (..., n, 3) in the palm frame."""

    P: mx.array
    R: mx.array
    V: mx.array | None = None
    W: mx.array | None = None


class HandKinematics:
    def __init__(self, m: mujoco.MjModel, root_body: str, joint_names: list[str]):
        root = m.body(root_body).id
        jidx = {n: i for i, n in enumerate(joint_names)}
        nj = len(joint_names)
        sub = [b for b in range(m.nbody) if self._is_descendant(m, b, root) and b != root]
        self.body_ids = [root] + sub  # MuJoCo's tree order (parents before children)
        self.local = {b: i for i, b in enumerate(self.body_ids)}
        self.names = [m.body(b).name for b in self.body_ids]
        self.n = len(self.body_ids)
        depth = {root: 0}
        parent, jnt, axis, anchor, pos, rot = [-1], [nj], [[1.0, 0, 0]], [[0.0, 0, 0]], [[0.0, 0, 0]], [np.eye(3)]
        for b in sub:
            depth[b] = depth[m.body_parentid[b]] + 1
            parent.append(self.local[m.body_parentid[b]])
            hinges = list(range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))
            if len(hinges) > 1 or (hinges and m.jnt_type[hinges[0]] != mujoco.mjtJoint.mjJNT_HINGE):
                raise ValueError(f"{m.body(b).name}: only single-hinge bodies are supported")
            if hinges:
                j = hinges[0]
                jnt.append(jidx[m.joint(j).name]), axis.append(m.jnt_axis[j]), anchor.append(m.jnt_pos[j])
            else:  # fixed body: a "joint" at the extra zero angle
                jnt.append(nj), axis.append([1.0, 0, 0]), anchor.append([0.0, 0, 0])
            pos.append(m.body_pos[b])
            q = np.zeros(9)
            mujoco.mju_quat2Mat(q, m.body_quat[b])
            rot.append(q.reshape(3, 3))
        by_depth = [[i for i, b in enumerate(self.body_ids) if depth[b] == dlev] for dlev in range(1, max(depth.values()) + 1)]
        order = [0] + [i for ids in by_depth for i in ids]  # the level-ordered layout forward() builds
        # per depth: (local ids, parents, joint ids, axes, anchors, pos, rot). A parent is always in the previous level;
        # `parents` is None for the root's children, an int n when they are the previous level's first n bodies in
        # order (a slice), else their indices in the previous level (a gather)
        self.levels = []
        prev = [0]
        for ids in by_depth:
            f = lambda a: mx.array(np.array([a[i] for i in ids], np.float32))  # noqa: E731
            pidx = [prev.index(parent[i]) for i in ids]
            par = None if prev == [0] else len(ids) if pidx == list(range(len(ids))) else mx.array(np.array(pidx, np.int32))
            self.levels.append((ids, par, mx.array(np.array([jnt[i] for i in ids], np.int32)), f(axis), f(anchor), f(pos), f(rot)))
            prev = ids
        self.skews = [mx.array(np.cross(np.array(lv[3])[:, None, :], -np.eye(3)[None]).astype(np.float32)) for lv in self.levels]  # [a]x
        self.unpermute = mx.array(np.argsort(np.array(order)).astype(np.int32))
        self.nj = nj
        # the closed-form gradient's tables: each joint's body, that body's parent, the joint's local axis and anchor,
        # and the subtree mask (joint j moves its body and every body below it)
        jb = [None] * nj
        for i in range(1, self.n):
            if jnt[i] < nj:
                jb[jnt[i]] = i
        if any(b is None for b in jb):
            raise ValueError("every joint needs a hinge body")
        sub = np.zeros((nj, self.n), np.float32)
        for j, b0 in enumerate(jb):
            for b in range(self.n):
                c = b
                while c > 0 and c != b0:
                    c = parent[c]
                sub[j, b] = c == b0
        self._jb = mx.array(np.array(jb, np.int32))
        self._jp = mx.array(np.array([parent[i] for i in jb], np.int32))
        self._ja = mx.array(np.array([axis[i] for i in jb], np.float32))
        self._jc = mx.array(np.array([anchor[i] for i in jb], np.float32))
        self._sub = mx.array(sub)

        # the kernel's tables, in local body order
        self._k_parent = mx.array(np.array(parent, np.int32))
        self._k_jnt = mx.array(np.array(jnt, np.int32))
        self._k_axis = mx.array(np.array(axis, np.float32).reshape(-1))
        self._k_anc = mx.array(np.array(anchor, np.float32).reshape(-1))
        self._k_pos = mx.array(np.array(pos, np.float32).reshape(-1))
        self._k_rot = mx.array(np.array(rot, np.float32).reshape(-1))

        @mx.custom_function
        def fk_pos(q):
            return self._forward_kernel(q)

        @fk_pos.vjp
        def fk_pos_vjp(primals, cotangents, outputs):
            return self._vjp(*outputs, *cotangents)

        @mx.custom_function
        def fk_vel(q, qd):
            return self._forward_kernel(q, qd)

        @fk_vel.vjp
        def fk_vel_vjp(primals, cotangents, outputs):
            P, R, V, W = outputs
            gP, gR, gV, gW = cotangents
            return self._vjp(P, R, gP, gR, V, W, gV, gW)

        self._fk_pos, self._fk_vel = fk_pos, fk_vel
        self.sites = {}
        for s in range(m.nsite):
            if m.site_bodyid[s] in self.local:
                self.sites[m.site(s).name] = (self.local[m.site_bodyid[s]], mx.array(m.site_pos[s], dtype=mx.float32),
                                              quat_to_mat(mx.array(m.site_quat[s], dtype=mx.float32)))  # fmt: skip

    @staticmethod
    def _is_descendant(m, b: int, root: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return b == root

    def index(self, body_name: str) -> int:
        return self.names.index(body_name)

    def forward(self, q: mx.array, qd: mx.array | None = None) -> HandFK:
        """Body poses (and with qd velocities) in the palm frame; with set_analytic_vjp(True) the same values with the
        closed-form gradient."""
        if not _ANALYTIC_VJP[0]:
            return self._forward_rec(q, qd)
        if qd is None:
            return HandFK(*self._fk_pos(q))
        return HandFK(*self._fk_vel(q, qd))

    def _forward_kernel(self, q: mx.array, qd: mx.array | None = None):
        """_forward_rec's values (to float rounding) from one Metal / CUDA kernel: (P, R) or (P, R, V, W)."""
        lead, n = q.shape[:-1], self.n
        q2 = q.reshape(-1, self.nj).astype(mx.float32)
        B = q2.shape[0]
        tables = [self._k_parent, self._k_jnt, self._k_axis, self._k_anc, self._k_pos, self._k_rot]
        vel = qd is not None
        ins = [q2, qd.reshape(-1, self.nj).astype(mx.float32)] + tables if vel else [q2] + tables
        shapes = [(B, n, 3), (B, n, 3, 3)] + ([(B, n, 3), (B, n, 3)] if vel else [])
        outs = _fk_kernel(vel)(inputs=ins, template=[("N", n), ("NJ", self.nj)], grid=(B, 1, 1),
                               threadgroup=(min(B, 256), 1, 1), output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes))  # fmt: skip
        return tuple(o.reshape(lead + o.shape[1:]) for o in outs)

    def _vjp(self, P, R, gP, gR, V=None, W=None, gV=None, gW=None):
        """The gradient of <gP, P> + <gR, R> (+ <gV, V> + <gW, W>) w.r.t. q (and qd). A small rotation dq_j turns the
        subtree of joint j rigidly about its world axis z_j through its anchor o_j: dP_b = z_j x (P_b - o_j) dq_j,
        dR_b = [z_j]x R_b dq_j, so dq_j's gradient is z_j . sum over the subtree of (P_b x gP_b + sum_c R_b,c x gR_b,c)
        - o_j x gP_b. With velocities, V_b = sum_k z_k qd_k x (P_b - o_k), W_b = sum_k z_k qd_k over b's joints, which
        gives qd_j's gradient z_j . sum (P_b x gV_b - o_j x gV_b + gW_b), and the rotation also turns the subtree's own
        velocity terms and moves its points under the parent's angular velocity W_p (second-order terms below, with
        the parent's P_p, V_p, W_p). Every subtree sum is one matmul with the subtree mask."""
        jb = self._jb
        Rj = R[..., jb, :, :]
        z = mv3(Rj, self._ja)
        o = P[..., jb, :] + mv3(Rj, self._jc)
        m = _cross(T(R), T(gR)).sum(-2)  # sum over R's columns c of R_c x gR_c
        feats = [gP, _cross(P, gP) + m]
        vel = V is not None
        if vel:
            outer = (P[..., :, None] * gV[..., None, :]).reshape(P.shape[:-1] + (9,))
            feats += [gV, outer, _cross(V, gV), gW, _cross(W, gW)]
        S = mx.matmul(self._sub, mx.concatenate(feats, -1))
        sgP, s1 = S[..., 0:3], S[..., 3:6]
        vec = s1 - _cross(o, sgP)
        if not vel:
            return (z * vec).sum(-1)
        sG, A, sVG, sgW, sWgW = S[..., 6:9], S[..., 9:18].reshape(S.shape[:-1] + (3, 3)), S[..., 18:21], S[..., 21:24], S[..., 24:27]
        jp = self._jp
        Pp, Vp, Wp = P[..., jp, :], V[..., jp, :], W[..., jp, :]
        sPxG = mx.stack((A[..., 1, 2] - A[..., 2, 1], A[..., 2, 0] - A[..., 0, 2], A[..., 0, 1] - A[..., 1, 0]), -1)
        gqd = (z * (sPxG - _cross(o, sG) + sgW)).sum(-1)

        def dot(a, b):
            return (a * b).sum(-1, keepdims=True)

        vvec = (sVG - _cross(Vp, sG) - mv3(A, Wp) + Pp * dot(Wp, sG) - Wp * dot(Pp, sG)
                + mv3(T(A), Wp) - sG * dot(o, Wp) + Wp * dot(o, sG) + sWgW - _cross(Wp, sgW))  # fmt: skip
        return (z * (vec + vvec)).sum(-1), gqd

    def _forward_rec(self, q: mx.array, qd: mx.array | None = None) -> HandFK:
        """One vectorized step per tree level on that level's bodies only (each level's frames are kept apart and
        joined once at the end; parents come from the previous level by a slice where the order allows)."""
        lead = q.shape[:-1]
        qe = mx.concatenate((q, mx.zeros(lead + (1,))), -1)
        vel = qd is not None
        qde = mx.concatenate((qd, mx.zeros(lead + (1,))), -1) if vel else None
        Ps, Rs = [mx.zeros(lead + (1, 3))], [mx.broadcast_to(mx.eye(3), lead + (1, 3, 3))]
        Vs, Ws = [mx.zeros(lead + (1, 3))], [mx.zeros(lead + (1, 3))]
        for (_, par, jn, ax, anc, pos, rot), skew in zip(self.levels, self.skews):
            ang = qe[..., jn]
            if par is None:  # children of the root, whose frame is the palm frame at rest
                pp = Rp = wp = vp = None
                anchor_w = pos + mv3(rot, anc)
                Rb = _rotate_about(mx.broadcast_to(rot, ang.shape + (3, 3)), ax, skew, ang)
            else:
                take = (lambda a, k=par: a[..., :k, :]) if isinstance(par, int) else (lambda a, k=par: a[..., k, :])  # noqa: E731
                Rp = Rb[..., :par, :, :] if isinstance(par, int) else Rb[..., par, :, :]
                pp = take(pb)
                if vel:
                    wp, vp = take(wb), take(vb)
                Rb = mm3(Rp, rot)
                anchor_w = pp + mv3(Rp, pos) + mv3(Rb, anc)
                Rb = _rotate_about(Rb, ax, skew, ang)
            pb = anchor_w - mv3(Rb, anc)
            if vel:
                axis_w = mv3(Rb, ax) * qde[..., jn][..., None]
                if par is None:
                    wb, vb = axis_w, _cross(axis_w, pb - anchor_w)
                else:
                    wb = wp + axis_w
                    vb = vp + _cross(wp, pb - pp) + _cross(axis_w, pb - anchor_w)
                Ws.append(wb), Vs.append(vb)
            Ps.append(pb), Rs.append(Rb)
        u = self.unpermute
        P, R = mx.concatenate(Ps, -2)[..., u, :], mx.concatenate(Rs, -3)[..., u, :, :]
        return HandFK(P, R, mx.concatenate(Vs, -2)[..., u, :] if vel else None, mx.concatenate(Ws, -2)[..., u, :] if vel else None)

    def site(self, fk: HandFK, name: str):
        """A site's position and rotation in the palm frame."""
        b, off_p, off_R = self.sites[name]
        Rb = fk.R[..., b, :, :]
        return fk.P[..., b, :] + mv3(Rb, off_p), mm3(Rb, off_R)

    def site_velocity(self, fk: HandFK, name: str) -> mx.array:
        """A site's linear velocity in the palm frame (forward() with joint velocities)."""
        b, off_p, _ = self.sites[name]
        return fk.V[..., b, :] + _cross(fk.W[..., b, :], mv3(fk.R[..., b, :, :], off_p))

    def site_positions(self, q: mx.array, names: list[str]) -> mx.array:
        fk = self.forward(q)
        return mx.stack([self.site(fk, n)[0] for n in names], -2)
