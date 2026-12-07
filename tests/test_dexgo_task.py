"""DexGO's task model (supermimic_mlx.dex.dexgo.task): the observation, critic and memory layouts, the finger links'
inertial centres against MuJoCo, hand-computed goal errors, the local geometry against a brute force (and its
gradients), invariance to a world rotation of the scene (Review Focus 1), the finger observation noise, the memory
recursion and the gravity slice."""

import functools
import math

import mlx.core as mx
import mujoco
import numpy as np
import pytest

from supermimic_mlx import nprot
from supermimic_mlx.dex import kinematics
from supermimic_mlx.dex.dexgo import env as E
from supermimic_mlx.dex.dexgo import reward as R
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo import task as T
from supermimic_mlx.dex.dexgo.objects import surface_points
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects

OBJ = _test_objects()[:3]
WIDTHS = (10.0, 8.0, 6.4, 5.12, 4.1, 3.28, 2.62, 2.0, 1.4, 1.0, 0.7, 0.5)
GOAL_FIELDS = ("G_p", "G_R", "C_p", "C_R", "q_goal", "sigma", "task", "obj", "anchor")
LINKS = [f"right_finger{f}_link{j}" for f in range(1, 6) for j in range(1, 5)]


# ------------------------------------------------------------------ helpers
@functools.lru_cache(maxsize=1)
def _model():
    return sc.build_model(OBJ)


@functools.lru_cache(maxsize=1)
def _task():
    return T.DexGoTask(_model()[0], OBJ)


def _np(a) -> np.ndarray:
    return np.array(a, copy=True)


def _mx(d: dict) -> dict:
    return {k: mx.array(np.asarray(v, np.float32)) for k, v in d.items()}


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rodrigues(axis, angle):
    a = _unit(axis)
    K = nprot.skew(a)
    return np.eye(3) * math.cos(angle) + math.sin(angle) * K + (1 - math.cos(angle)) * np.outer(a, a)


def _rand_rot(rng, n):
    return nprot.quat_to_mat(_unit(rng.normal(size=(n, 4))))


def _x(q, pC, RC, pW, RW, qd=None, vC=None, wC=None, vW=None, wW=None):
    """A float64 state (N, 76) assembled slice by slice (reward.unpack's layout)."""
    q = np.atleast_2d(np.asarray(q, np.float64))
    n = q.shape[0]

    def z(v, k):
        return np.zeros((n, k)) if v is None else np.broadcast_to(np.asarray(v, np.float64), (n, k))

    RC = np.broadcast_to(np.asarray(RC, np.float64), (n, 3, 3)).reshape(n, 9)
    RW = np.broadcast_to(np.asarray(RW, np.float64), (n, 3, 3)).reshape(n, 9)
    return np.concatenate((q, z(qd, 20), z(pC, 3), RC, z(vC, 3), z(wC, 3), z(pW, 3), RW, z(vW, 3), z(wW, 3)), -1)


def _lo_hi():
    t = _task()
    return _np(t.lo).astype(np.float64), _np(t.hi).astype(np.float64)


def _mem(rng, n):
    """A random memory (NumPy, float64) of n worlds: goals near the hand, a width from the curriculum's list, a
    one-hot task, 0/1 contacts."""
    lo, hi = _lo_hi()
    task = np.zeros((n, 15))
    task[np.arange(n), rng.integers(0, 15, n)] = 1.0
    contact = (rng.random((n, 26)) < 0.3).astype(np.float64)
    contact[:, [5, 9, 13, 17, 21]] = 0.0  # the link{f}_1 channels are always zero
    mem = {"G_p": np.array([0.0, 0.0, 1.0]) + rng.uniform(-0.3, 0.3, (n, 3)), "G_R": _rand_rot(rng, n),
           "C_p": rng.uniform([-0.03, -0.03, 0.05], [0.03, 0.03, 0.12], (n, 3)), "C_R": _rand_rot(rng, n),
           "q_goal": rng.uniform(lo, hi, (n, 20)), "sigma": rng.choice(WIDTHS, n), "task": task,
           "obj": rng.integers(0, len(OBJ), n).astype(np.float64),
           "anchor": rng.uniform([-0.03, -0.03, 0.05], [0.03, 0.03, 0.12], (n, 3)), "cmd": rng.uniform(lo, hi, (n, 20)),
           "a1": rng.uniform(-1, 1, (n, 26)), "a2": rng.uniform(-1, 1, (n, 26)), "contact": contact,
           "no_contact": rng.integers(0, 9, n).astype(np.float64),
           "age": rng.integers(0, 600, n).astype(np.float64)}  # fmt: skip
    assert list(mem) == list(T.MEM_DIMS)
    return mem


def _scene(rng, n):
    """World-frame quantities of n random worlds: the wrist anywhere near the workspace centre at any orientation, the
    object 5-12 cm out in its frame, moving; random joints and velocities."""
    lo, hi = _lo_hi()
    RW = _rand_rot(rng, n)
    pW = np.array(sc.WORKSPACE_CENTRE) + rng.uniform(-0.3, 0.3, (n, 3))
    pC = rng.uniform([-0.04, -0.04, 0.05], [0.04, 0.04, 0.12], (n, 3))
    RC = _rand_rot(rng, n)
    return {"pW": pW, "RW": RW, "vW": rng.normal(0, 0.3, (n, 3)), "wW": rng.normal(0, 1, (n, 3)),
            "p_obj": pW + np.einsum("nij,nj->ni", RW, pC), "R_obj": RW @ RC, "v_obj": rng.normal(0, 0.3, (n, 3)),
            "w_obj": rng.normal(0, 2, (n, 3)), "q": rng.uniform(lo, hi, (n, 20)),
            "qd": rng.normal(0, 1, (n, 20))}  # fmt: skip


def _pack(s: dict) -> np.ndarray:
    """reward.pack_state of a scene (world frame, float64)."""
    return R.pack_state({"wrist_pos": s["pW"], "wrist_quat": nprot.mat_to_quat(s["RW"]),
                         "wrist_vel": np.concatenate((s["vW"], s["wW"]), -1), "finger_q": s["q"], "finger_qd": s["qd"],
                         "object_pos": s["p_obj"], "object_quat": nprot.mat_to_quat(s["R_obj"]),
                         "object_vel": np.concatenate((s["v_obj"], s["w_obj"]), -1)})  # fmt: skip


def _points(mem: dict) -> mx.array:
    return _task().points[mx.array(np.asarray(mem["obj"]).astype(np.int32))]


def _case(rng, n):
    """(x, mem, xi, points) as MLX arrays for n random worlds."""
    x = _pack(_scene(rng, n))
    mem = _mem(rng, n)
    xi = rng.uniform(0, 1, (n, T.XI_DIM))
    return mx.array(x), _mx(mem), mx.array(xi.astype(np.float32)), _points(mem)


def _slice(a, slices: dict, name: str) -> np.ndarray:
    s, e = slices[name]
    return _np(a[..., s:e]).astype(np.float64)


def _tiles(slices: dict, dim: int) -> bool:
    spans = sorted(slices.values())
    return spans[0][0] == 0 and spans[-1][1] == dim and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


# ------------------------------------------------------------------ layouts
def test_layouts():
    """actor_obs is 141 wide and critic_obs 262, each slice table tiles its vector exactly; the critic is the
    noise-free observation followed by its privileged parts, in CRITIC_SLICES order; MEM_DIM is 164 and memory
    flattens and unflattens losslessly; the context is the env's 5 values and the 7 shape features."""
    task = _task()
    rng = np.random.default_rng(0)
    n = 6
    x, mem, xi, pts = _case(rng, n)
    obs = task.actor_obs(x, mem, pts)
    crit = task.critic_obs(x, mem, xi, pts)
    assert T.OBS_DIM == 141 and T.CRITIC_DIM == 262
    assert obs.shape == (n, T.OBS_DIM) and crit.shape == (n, T.CRITIC_DIM)
    assert obs.dtype == mx.float32 and crit.dtype == mx.float32
    assert np.isfinite(_np(obs)).all() and np.isfinite(_np(crit)).all()
    assert _tiles(T.OBS_SLICES, T.OBS_DIM) and _tiles(T.CRITIC_SLICES, T.CRITIC_DIM)
    assert list(T.OBS_SLICES) == ["eG", "eC", "eH", "eq", "geo", "q", "pd", "gravity"]
    assert T.OBS_SLICES["geo"] == (38, 98) and T.OBS_SLICES["gravity"] == (138, 141)
    assert list(T.CRITIC_SLICES) == ["obs", "contact", "xi", "object_vel", "wrist_vel", "sigma", "task", "a1", "a2",
                                     "no_contact", "age", "drop_dist"]  # fmt: skip
    assert T.CRITIC_SLICES["sigma"] == (191, 192) and T.CRITIC_SLICES["drop_dist"] == (261, 262)

    # the joint slices, then the critic's parts
    u = R.unpack(_np(x).astype(np.float64))
    m = {k: _np(v).astype(np.float64) for k, v in mem.items()}
    np.testing.assert_allclose(_slice(obs, T.OBS_SLICES, "eq"), m["q_goal"] - u["q"], atol=1e-6)
    np.testing.assert_allclose(_slice(obs, T.OBS_SLICES, "q"), u["q"], atol=1e-7)
    np.testing.assert_allclose(_slice(obs, T.OBS_SLICES, "pd"), m["cmd"] - u["q"], atol=1e-6)
    c = lambda name: _slice(crit, T.CRITIC_SLICES, name)  # noqa: E731
    np.testing.assert_allclose(c("obs"), _np(obs), atol=1e-6)
    np.testing.assert_array_equal(c("contact"), m["contact"])
    np.testing.assert_allclose(c("xi"), _np(xi), atol=1e-7)
    np.testing.assert_allclose(c("object_vel"), np.concatenate((u["vC"], u["wC"]), -1), atol=1e-6)
    RWt = np.swapaxes(u["RW"], -1, -2)
    w_vel = np.concatenate((np.einsum("nij,nj->ni", RWt, u["vW"]), np.einsum("nij,nj->ni", RWt, u["wW"])), -1)
    np.testing.assert_allclose(c("wrist_vel"), w_vel, atol=1e-5)
    np.testing.assert_allclose(c("sigma")[:, 0], m["sigma"] / 10, atol=1e-6)
    np.testing.assert_array_equal(c("task"), m["task"])
    np.testing.assert_allclose(c("a1"), m["a1"], atol=1e-7)
    np.testing.assert_allclose(c("a2"), m["a2"], atol=1e-7)
    np.testing.assert_allclose(c("no_contact")[:, 0], m["no_contact"] / 10, atol=1e-6)
    np.testing.assert_allclose(c("age")[:, 0], m["age"] / 600, atol=1e-6)
    np.testing.assert_allclose(c("drop_dist")[:, 0], R.seg_distance(u["pC"], m["anchor"], m["C_p"]), atol=1e-6)
    # the caller's clean geometry (one kinematics pass per state) gives the same vectors
    um = R.unpack(x)
    geo = task.geometry(um["q"], um["pC"], um["RC"], pts)
    np.testing.assert_array_equal(_np(task.actor_obs(x, mem, pts, geo=geo)), _np(obs))
    np.testing.assert_array_equal(_np(task.critic_obs(x, mem, xi, pts, geo=geo)), _np(crit))

    # memory
    assert T.MEM_DIM == 164
    assert list(T.MEM_DIMS) == ["G_p", "G_R", "C_p", "C_R", "q_goal", "sigma", "task", "obj", "anchor", "cmd", "a1",
                                "a2", "contact", "no_contact", "age"]  # fmt: skip
    flat = T.flatten_memory(mem)
    assert flat.shape == (n, T.MEM_DIM)
    back = T.unflatten_memory(flat)
    assert list(back) == list(T.MEM_DIMS)
    for k, v in mem.items():
        assert back[k].shape == v.shape, k
        np.testing.assert_array_equal(_np(back[k]), _np(v), err_msg=k)
    fresh = T.reset_memory(3)
    assert {k: v.shape for k, v in fresh.items()} == {k: (3,) + s for k, s in T.MEM_DIMS.items()}
    np.testing.assert_array_equal(_np(fresh["G_R"]), np.broadcast_to(np.eye(3), (3, 3, 3)))
    np.testing.assert_array_equal(_np(fresh["C_R"]), np.broadcast_to(np.eye(3), (3, 3, 3)))
    assert (_np(fresh["sigma"]) > 0).all() and _np(fresh["age"]).sum() == 0 and _np(fresh["a1"]).sum() == 0
    assert T.flatten_memory(fresh).shape == (3, T.MEM_DIM)
    # every key is its own array: writing one in place (MLX item assignment) leaves the others as they were
    before = {k: _np(v) for k, v in fresh.items()}
    for k in T.MEM_DIMS:
        m = T.reset_memory(3)
        m[k][1] = 7.0
        assert (_np(m[k])[1] == 7.0).all(), k
        for other in T.MEM_DIMS:
            if other != k:
                np.testing.assert_array_equal(_np(m[other]), before[other], err_msg=f"writing {k} changed {other}")

    # context: DexGoEnv.context() then the 7 shape features
    assert T.XI_DIM == len(E.CONTEXT_FIELDS) + 7 == 12
    for p in _test_objects():
        f = T.shape_features(p)
        assert f.shape == (7,)
        onehot = [float(p.section == s) for s in ("round", "square", "hex")]
        np.testing.assert_array_equal(f, [p.length, p.width, *onehot, p.taper, p.bulge])

    # attributes
    assert task.dt == 0.05 and task.num_contacts == 26
    assert task.points.shape == (len(OBJ), 512, 3) and task.points.dtype == mx.float32
    np.testing.assert_allclose(_np(task.points[1]), surface_points(OBJ[1], 512, seed=0), atol=1e-7)
    m_, ix = _model()
    lo, hi = m_.actuator_ctrlrange[ix.finger_act].T
    np.testing.assert_allclose(_np(task.lo), lo, atol=1e-7)
    np.testing.assert_allclose(_np(task.hi), hi, atol=1e-7)
    h = mx.array(rng.normal(size=(n, T.OBS_DIM)).astype(np.float32))
    np.testing.assert_array_equal(_np(task.flatten_history(h)), _np(h))


# ------------------------------------------------------------------ kinematics
def test_link_points_match_mujoco():
    """link_points(q) equals MuJoCo's xipos of the 20 finger links in the wrist frame for 8 random hand poses (wrist
    anywhere, any orientation) of a DexGoEnv (1e-5), with the recursive and the Metal (analytic VJP) kinematics."""
    env = E.DexGoEnv(8, OBJ[:1], seed=0, nthread=1, randomize=False, action_frame="wrist")
    task = T.DexGoTask(env.model, env.objects)
    rng = np.random.default_rng(1)
    lo, hi = env.finger_lo, env.finger_hi
    pW = np.array(sc.WORKSPACE_CENTRE) + rng.uniform(-0.3, 0.3, (8, 3))
    wq = _unit(rng.normal(size=(8, 4)))
    q = rng.uniform(lo, hi, (8, 20))
    far = np.broadcast_to([0.4, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (8, 7))
    xipos = env.batch.bind("xipos")  # an output field: filled by the batch's calls after it is bound
    env.reset(np.arange(8), np.zeros(8, np.int64), pW, wq, q, far)
    s = env.state()
    xipos = xipos[:, [env.model.body(b).id for b in LINKS]]  # (8, 20, 3), world frame
    RW = nprot.quat_to_mat(s["wrist_quat"])
    expect = np.einsum("nji,nkj->nki", RW, xipos - s["wrist_pos"][:, None, :])
    assert np.abs(expect).max() > 0.05
    qm = mx.array(s["finger_q"].astype(np.float32))
    prev = kinematics.analytic_vjp()
    for analytic in (False, True):
        kinematics.set_analytic_vjp(analytic)
        try:
            got = _np(task.link_points(qm))
        finally:
            kinematics.set_analytic_vjp(prev)
        assert got.shape == (8, 20, 3)
        np.testing.assert_allclose(got, expect, atol=1e-5)


# ------------------------------------------------------------------ goal errors
def test_goal_error_slices():
    """A constructed state: the wrist turned 90 deg about world z, the object 2 cm short of G* along world x. World 0
    holds the target grasp (C = C*) at G*'s orientation; world 1 adds a 20 deg turn about world x to G* and a 5 mm /
    10 deg offset (wrist x / wrist y) to C*. The eG, eC and eH slices equal encode_np of the hand-computed vectors
    (1e-5)."""
    task = _task()
    a, b = math.radians(20), math.radians(10)
    RW = _rodrigues([0, 0, 1], math.pi / 2)
    pW = np.array([0.1, -0.2, 1.0])
    pC, RC = np.array([0.0, 0.0, 0.1]), _rodrigues([1, 1, 0], 0.7)
    p_obj, R_obj = pW + RW @ pC, RW @ RC
    d = np.array([0.02, 0.0, 0.0])
    x = _x(np.zeros((2, 20)), pC, RC, pW, RW)
    rng = np.random.default_rng(2)
    mem = _mem(rng, 2)
    mem["G_p"] = np.stack([p_obj + d] * 2)
    mem["G_R"] = np.stack([R_obj, _rodrigues([1, 0, 0], a) @ R_obj])
    mem["C_p"] = np.stack([pC, pC + [0.005, 0.0, 0.0]])
    mem["C_R"] = np.stack([RC, _rodrigues([0, 1, 0], b) @ RC])
    obs = task.actor_obs(mx.array(x.astype(np.float32)), _mx(mem), _points(mem))

    # by hand: R_W^T (0.02, 0, 0) = (0, -0.02, 0); R_W^T (a, 0, 0) = (0, -a, 0); R_W^T Rx(a) R_W = Ry(-a)
    th = -(a + b)  # R_W^T H_R = Ry(-a) Ry(-b) in world 1
    c, s = math.cos(th), math.sin(th)
    Cp1 = pC + [0.005, 0.0, 0.0]
    eG = [[0, -0.02, 0, 0, 0, 0], [0, -0.02, 0, 0, -a, 0]]
    eC = [[0, 0, 0, 0, 0, 0], [0.005, 0, 0, 0, b, 0]]
    # e^H_p = R_W^T (H_p - p_W) = pC + R_W^T d - (R_W^T H_R) C*_p
    eH = [[0, -0.02, 0, 0, 0, 0],
          [pC[0] - (c * Cp1[0] + s * Cp1[2]), -0.02, pC[2] - (-s * Cp1[0] + c * Cp1[2]), 0, th, 0]]  # fmt: skip
    for name, v, groups in (("eG", eG, ("G_p", "G_r")), ("eC", eC, ("C_p", "C_r")), ("eH", eH, ("H_p", "H_r"))):
        v = np.array(v, np.float64)
        p_grp, r_grp = groups
        expect = np.concatenate((R.encode_np(v[:, :3], *R.ENC[p_grp]), R.encode_np(v[:, 3:], *R.ENC[r_grp])), -1)
        np.testing.assert_allclose(_slice(obs, T.OBS_SLICES, name), expect, atol=1e-5, err_msg=name)


# ------------------------------------------------------------------ local geometry
def _mujoco_links(m, q: np.ndarray) -> np.ndarray:
    """The 20 links' inertial centres in the wrist frame for joints q (n, 20), by mj_kinematics."""
    d = mujoco.MjData(m)
    ix = _model()[1]
    ids = [m.body(b).id for b in LINKS]
    wrist = m.body("wrist").id
    out = []
    for qi in q:
        d.qpos[ix.finger_qpos] = qi
        mujoco.mj_kinematics(m, d)
        Rw = d.xmat[wrist].reshape(3, 3)
        out.append((d.xipos[ids] - d.xpos[wrist]) @ Rw)
    return np.array(out)


def test_local_geometry_bruteforce():
    """For random joints, object poses and objects, geometry() is the vector from each link's inertial centre to its
    nearest of the object's 512 surface points, as a NumPy brute force over the transformed points (1e-5; a near tie,
    two points within 1e-5 m of the same distance, may pick either, so there only the distance is compared). The
    gradient flows through the chosen point and the link: d/dpC of sum(W geo) is W summed over the links, the joint
    gradient is finite and the same with the analytic VJP on and off."""
    task = _task()
    m = _model()[0]
    rng = np.random.default_rng(3)
    n = 32
    lo, hi = _lo_hi()
    q = rng.uniform(lo, hi, (n, 20)).astype(np.float32)
    pC = rng.uniform([-0.05, -0.05, 0.02], [0.05, 0.05, 0.16], (n, 3)).astype(np.float32)
    RC = _rand_rot(rng, n).astype(np.float32)
    obj = rng.integers(0, len(OBJ), n)
    pts = task.points[mx.array(obj.astype(np.int32))]
    qm, pCm, RCm = mx.array(q), mx.array(pC), mx.array(RC)
    geo = _np(task.geometry(qm, pCm, RCm, pts)).astype(np.float64)
    assert geo.shape == (n, 20, 3)

    L = _mujoco_links(m, q.astype(np.float64))
    P = pC[:, None, :].astype(np.float64) + np.einsum("nij,nkj->nki", RC.astype(np.float64),
                                                       _np(pts).astype(np.float64))  # (n, 512, 3) wrist frame
    dist = np.linalg.norm(P[:, None, :, :] - L[:, :, None, :], axis=-1)  # (n, 20, 512)
    k = dist.argmin(-1)
    expect = P[np.arange(n)[:, None], k] - L
    ds = np.sort(dist, -1)
    clear = ds[..., 1] - ds[..., 0] > 1e-5
    assert clear.mean() > 0.95
    np.testing.assert_allclose(geo[clear], expect[clear], atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(geo, axis=-1), ds[..., 0], atol=1e-5)
    assert ds[..., 0].min() < 0.02 and ds[..., 0].max() > 0.05  # near and far links

    # gradients
    W = mx.array(rng.normal(size=(n, 20, 3)).astype(np.float32))

    def loss(q_, pC_):
        g = task.geometry(q_, pC_, RCm, pts)
        return (g * W).sum() + (R.encode(g, *R.ENC["geo"]) ** 2).sum()

    def loss_lin(pC_):
        return (task.geometry(qm, pC_, RCm, pts) * W).sum()

    grads, prev = [], kinematics.analytic_vjp()
    for analytic in (False, True):
        kinematics.set_analytic_vjp(analytic)
        try:
            gq, gp = mx.grad(loss, argnums=(0, 1))(qm, pCm)
            g_lin = mx.grad(loss_lin)(pCm)
            mx.eval(gq, gp, g_lin)
        finally:
            kinematics.set_analytic_vjp(prev)
        gq, gp = _np(gq), _np(gp)
        assert np.isfinite(gq).all() and np.isfinite(gp).all(), analytic
        assert np.abs(gq).max() > 0 and np.abs(gp).max() > 0
        np.testing.assert_allclose(_np(g_lin), _np(W.sum(1)), atol=1e-5)  # the chosen point moves with the object
        grads.append(gq)
    np.testing.assert_allclose(grads[1], grads[0], rtol=1e-3, atol=1e-3 * np.abs(grads[0]).max())


def test_geometry_points_forms():
    """geometry() takes each world's own points (task.points[obj], leading dims equal to the joints' or 1) or one
    object's (n_points, 3). The whole table task.points is refused, also with as many worlds as objects (where its
    shape is the per-world one), as are shapes that do not line up; actor_obs inherits the check."""
    task = _task()
    rng = np.random.default_rng(8)
    n_obj = len(OBJ)

    def pose(*lead):
        n = math.prod(lead)
        q = rng.uniform(*_lo_hi(), (n, 20)).reshape(lead + (20,))
        pC = rng.uniform([-0.04, -0.04, 0.05], [0.04, 0.04, 0.12], (n, 3)).reshape(lead + (3,))
        return [mx.array(a.astype(np.float32)) for a in (q, pC, _rand_rot(rng, n).reshape(lead + (3, 3)))]

    q, pC, RC = pose(n_obj)  # as many worlds as objects
    one = task.points[1]
    per_world = task.points[mx.array(np.full(n_obj, 1, np.int32))]
    ref = _np(task.geometry(q, pC, RC, per_world))
    np.testing.assert_array_equal(_np(task.geometry(q, pC, RC, one)), ref)
    np.testing.assert_array_equal(_np(task.geometry(q, pC, RC, one[None])), ref)
    for bad in (task.points, mx.zeros((n_obj, 512, 4)), mx.zeros((2, n_obj, 512, 3)), mx.zeros((n_obj + 1, 512, 3)),
                mx.zeros((512,))):
        with pytest.raises(ValueError):
            task.geometry(q, pC, RC, bad)
    q5, pC5, RC5 = pose(5)
    with pytest.raises(ValueError):
        task.geometry(q5, pC5, RC5, task.points)
    x, mem, _, _ = _case(rng, n_obj)
    with pytest.raises(ValueError):
        task.actor_obs(x, mem, task.points)
    # windows (B, k): one object per world, broadcast over the steps
    qw, pCw, RCw = pose(n_obj, 4)
    obj = mx.array(np.arange(n_obj, dtype=np.int32))
    win = _np(task.geometry(qw, pCw, RCw, task.points[obj][:, None]))
    assert win.shape == (n_obj, 4, 20, 3)
    for j in range(4):
        step = _np(task.geometry(qw[:, j], pCw[:, j], RCw[:, j], task.points[obj]))
        np.testing.assert_allclose(win[:, j], step, atol=1e-6)


# ------------------------------------------------------------------ world-frame invariance (Review Focus 1)
def _rotated(s: dict, mem: dict, Q: np.ndarray) -> tuple[dict, dict]:
    """The scene and goal turned by Q about the world origin: wrist pose and velocities, the object's world pose and
    velocities, G*."""
    mv = lambda v: np.einsum("ij,nj->ni", Q, v)  # noqa: E731
    s2 = dict(s, pW=mv(s["pW"]), RW=Q @ s["RW"], vW=mv(s["vW"]), wW=mv(s["wW"]), p_obj=mv(s["p_obj"]),
              R_obj=Q @ s["R_obj"], v_obj=mv(s["v_obj"]), w_obj=mv(s["w_obj"]))  # fmt: skip
    return s2, dict(mem, G_p=mv(mem["G_p"]), G_R=Q @ mem["G_R"])


def test_yaw_invariance():
    """Turning the whole scene (wrist pose, the object's world pose, G*, the wrist's and the object's velocities)
    about world z leaves the clean actor observation and the critic input unchanged (1e-5); about any other axis only
    the gravity slice (in both) changes."""
    task = _task()
    rng = np.random.default_rng(4)
    n = 16
    s = _scene(rng, n)
    mem = _mem(rng, n)
    xi = mx.array(rng.uniform(0, 1, (n, T.XI_DIM)).astype(np.float32))
    pts = _points(mem)

    def views(s_, mem_):
        x = mx.array(_pack(s_))
        m = _mx(mem_)
        return _np(task.actor_obs(x, m, pts)).astype(np.float64), _np(task.critic_obs(x, m, xi, pts)).astype(np.float64)

    obs0, crit0 = views(s, mem)
    for yaw in (0.3, math.pi / 2, math.pi, -2.0):
        obs1, crit1 = views(*_rotated(s, mem, _rodrigues([0, 0, 1], yaw)))
        np.testing.assert_allclose(obs1, obs0, atol=1e-5, err_msg=f"yaw {yaw}")
        np.testing.assert_allclose(crit1, crit0, atol=1e-5, err_msg=f"yaw {yaw}")

    g0, g1 = T.OBS_SLICES["gravity"]
    rest = np.r_[0:g0, g1 : T.CRITIC_DIM]  # every critic entry but the gravity inside its observation
    for axis, angle in (([1, 0, 0], 0.7), ([0, 1, 0], -1.2), ([1, 1, 1], 2.5), ([0.3, -0.5, 0.2], math.pi)):
        Q = _rodrigues(axis, angle)
        obs1, crit1 = views(*_rotated(s, mem, Q))
        np.testing.assert_allclose(crit1[:, rest], crit0[:, rest], atol=1e-5, err_msg=str(axis))
        np.testing.assert_allclose(obs1[:, :g0], obs0[:, :g0], atol=1e-5)
        assert np.abs(obs1[:, g0:g1] - obs0[:, g0:g1]).max() > 0.1
        g = np.einsum("nji,j->ni", Q @ s["RW"], [0.0, 0.0, -1.0])  # the turned wrist's R^T g
        np.testing.assert_allclose(obs1[:, g0:g1], g, atol=1e-6)


# ------------------------------------------------------------------ observation noise
def test_noise():
    """With a key, U(+-0.02) noise on q enters every slice derived from q: the q, eq and pd slices move by the same
    draw (at most 0.02), the geometry is that of the noisy joints, and the goal and gravity slices are unchanged.
    Over 10k draws per joint the noise has mean 0 and std 0.02 / sqrt(3) (5 %). The same key gives the same draw, and
    a compiled actor_obs matches the eager one."""
    task = _task()
    rng = np.random.default_rng(5)
    n, draws = 500, 20
    s = _scene(rng, 1)
    s = {k: np.repeat(v, n, 0) for k, v in s.items()}
    x = mx.array(_pack(s))
    mem = _mx(_mem(rng, 1))
    mem = {k: mx.repeat(v, n, 0) for k, v in mem.items()}
    pts = _points({"obj": np.full(n, 1)})
    clean = _np(task.actor_obs(x, mem, pts)).astype(np.float64)
    sl = lambda a, k: a[:, T.OBS_SLICES[k][0] : T.OBS_SLICES[k][1]]  # noqa: E731
    u = R.unpack(x)
    noise = []
    for i in range(draws):
        noisy_m = task.actor_obs(x, mem, pts, key=mx.random.key(i))
        noisy = _np(noisy_m).astype(np.float64)
        dq = sl(noisy, "q") - sl(clean, "q")
        assert np.abs(dq).max() <= 0.02 + 1e-6
        np.testing.assert_allclose(sl(noisy, "eq") - sl(clean, "eq"), -dq, atol=1e-6)
        np.testing.assert_allclose(sl(noisy, "pd") - sl(clean, "pd"), -dq, atol=1e-6)
        for k in ("eG", "eC", "eH", "gravity"):
            np.testing.assert_array_equal(sl(noisy, k), sl(clean, k), err_msg=k)
        if i == 0:
            qs, qe = T.OBS_SLICES["q"]
            geo = task.geometry(noisy_m[:, qs:qe], u["pC"], u["RC"], pts)
            want = _np(R.encode(geo, *R.ENC["geo"]).reshape(n, 60))
            np.testing.assert_allclose(sl(noisy, "geo"), want, atol=1e-6)
            assert np.abs(sl(noisy, "geo") - sl(clean, "geo")).max() > 1e-3
            np.testing.assert_array_equal(_np(task.actor_obs(x, mem, pts, key=mx.random.key(0))), noisy)
            f = mx.compile(lambda x_, m_, p_, k_: task.actor_obs(x_, m_, p_, key=k_))
            np.testing.assert_allclose(_np(f(x, mem, pts, mx.random.key(0))), noisy, atol=1e-6)
        noise.append(dq)
    noise = np.concatenate(noise)  # (10000, 20)
    assert noise.shape == (10000, 20)
    assert np.abs(noise.mean(0)).max() < 6e-4
    np.testing.assert_allclose(noise.std(0), 0.02 / math.sqrt(3), rtol=0.05)
    assert not np.allclose(noise[:n], noise[n : 2 * n])  # different keys, different draws


# ------------------------------------------------------------------ the memory recursion
def test_advance():
    """finger_command clips at both joint limits; executed() scales the wrist action and carries the new command;
    pd_torque is the clipped PD law; advance() sets cmd, shifts a1 -> a2, stores the contacts, counts steps without
    contact (with 0/1 contacts exactly as no_contact_np, with probabilities (nc + 1) prod(1 - p)) and the age, and
    leaves the goal fields bit-identical."""
    task = _task()
    rng = np.random.default_rng(6)
    n = 8
    lo, hi = _lo_hi()
    cmd = np.where(np.arange(n)[:, None] % 2 == 0, lo, hi)
    cmd[4:6] = (lo + hi) / 2  # interior: a plain increment
    cmd[6] = lo + 0.01  # 0.01 rad above the lower limit: a full step down is clipped there
    a_q = np.where(np.arange(n)[:, None] % 2 == 0, -1.0, 1.0)
    a_q[4:6] = 0.5
    a_q[6] = -1.0
    cmd1 = _np(task.finger_command(mx.array(cmd.astype(np.float32)), mx.array(a_q.astype(np.float32))))
    expect = np.clip(cmd + 0.0417 * a_q, lo, hi)
    np.testing.assert_allclose(cmd1, expect, atol=1e-6)
    np.testing.assert_array_equal(cmd1[[0, 2, 6]], np.broadcast_to(lo.astype(np.float32), (3, 20)))
    np.testing.assert_array_equal(cmd1[[1, 3, 7]], np.broadcast_to(hi.astype(np.float32), (3, 20)))

    action = rng.uniform(-1, 1, (n, 26))
    u = _np(task.executed(mx.array(action.astype(np.float32)), mx.array(cmd1)))
    np.testing.assert_allclose(u, np.concatenate((0.03 * action[:, :3], 0.06 * action[:, 3:6], cmd1), -1), atol=1e-7)

    q, qd = rng.uniform(lo, hi, (n, 20)), rng.normal(0, 3, (n, 20))
    x = _x(q, np.zeros(3), np.eye(3), np.zeros(3), np.eye(3), qd=qd)
    kp, kd = rng.uniform(5.8, 6.2, n), rng.uniform(0.127, 0.156, n)
    tau = _np(task.pd_torque(mx.array(x.astype(np.float32)), mx.array(cmd1), mx.array(kp.astype(np.float32)),
                             mx.array(kd.astype(np.float32))))  # fmt: skip
    raw = kp[:, None] * (cmd1 - q) - kd[:, None] * qd
    np.testing.assert_allclose(tau, np.clip(raw, -2.0, 2.0), atol=1e-5)
    assert (np.abs(raw) > 2.0).any() and (np.abs(raw) < 2.0).any()

    mem_np = _mem(rng, n)
    contact = (rng.random((n, 26)) < 0.1).astype(np.float64)
    contact[:3] = 0.0  # no contact at all
    mem = _mx(mem_np)
    nxt = task.advance(mem, mx.array(action.astype(np.float32)), mx.array(cmd1), mx.array(contact.astype(np.float32)))
    assert list(nxt) == list(T.MEM_DIMS)
    np.testing.assert_array_equal(_np(nxt["cmd"]), cmd1)
    np.testing.assert_array_equal(_np(nxt["a1"]), action.astype(np.float32))
    np.testing.assert_array_equal(_np(nxt["a2"]), _np(mem["a1"]))
    np.testing.assert_array_equal(_np(nxt["contact"]), contact)
    np.testing.assert_array_equal(_np(nxt["no_contact"]), R.no_contact_np(mem_np["no_contact"], contact))
    np.testing.assert_array_equal(_np(nxt["age"]), mem_np["age"] + 1)
    for k in GOAL_FIELDS:
        assert _np(nxt[k]).tobytes() == _np(mem[k]).tobytes(), k
    # bool contacts work too; probabilities give the soft counter
    nb = task.advance(mem, mx.array(action.astype(np.float32)), mx.array(cmd1), mx.array(contact > 0))
    np.testing.assert_array_equal(_np(nb["no_contact"]), _np(nxt["no_contact"]))
    p = rng.uniform(0, 0.3, (n, 26))
    ns = task.advance(mem, mx.array(action.astype(np.float32)), mx.array(cmd1), mx.array(p.astype(np.float32)))
    np.testing.assert_allclose(_np(ns["no_contact"]), (mem_np["no_contact"] + 1) * np.prod(1 - p, -1), rtol=1e-5)


# ------------------------------------------------------------------ gravity
def test_gravity_slice():
    """The gravity slice is R_W^T (0, 0, -1): (0, 0, -1) for an identity wrist, (0, -1, 0) for a wrist turned 90 deg
    about world x."""
    task = _task()
    Rx = _rodrigues([1, 0, 0], math.pi / 2)
    x = np.concatenate([_x(np.zeros(20), [0, 0, 0.1], np.eye(3), [0, 0, 1], RW) for RW in (np.eye(3), Rx)])
    mem = _mem(np.random.default_rng(7), 2)
    obs = task.actor_obs(mx.array(x.astype(np.float32)), _mx(mem), _points(mem))
    g = _slice(obs, T.OBS_SLICES, "gravity")
    np.testing.assert_allclose(g[0], [0.0, 0.0, -1.0], atol=1e-7)
    np.testing.assert_allclose(g[1], Rx.T @ [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(g[1], [0.0, -1.0, 0.0], atol=1e-6)


def test_executed_scales_by_the_instances_wrist_pos_step():
    """Ruling P3-p: DexGoTask.executed uses the task's wrist_pos_step (0.03 by default), not the module constant."""
    model = _model()[0]
    rng = np.random.default_rng(0)
    action = rng.uniform(-1, 1, (5, 26)).astype(np.float32)
    cmd1 = rng.uniform(-1, 1, (5, 20)).astype(np.float32)
    assert _task().wrist_pos_step == E.WRIST_POS_STEP == 0.03
    for step in (0.03, 0.015):
        task = T.DexGoTask(model, OBJ, wrist_pos_step=step)
        assert task.wrist_pos_step == step
        u = _np(task.executed(mx.array(action), mx.array(cmd1)))
        want = np.concatenate((np.float32(step) * action[:, :3], np.float32(0.06) * action[:, 3:6], cmd1), -1)
        np.testing.assert_allclose(u, want, rtol=1e-6, atol=0)
