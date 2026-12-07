"""DexGO's state layout, goal errors, encoding, reward, drop and success rules (supermimic_mlx.dex.dexgo.reward): the
packed state against a DexGoEnv state, the 64-channel delta (round trip, world-frame invariance), so3_log at and near
pi in NumPy and MLX (Review Focus 2), the paper's encoding and psi, hand-computed errors and reward terms, NumPy / MLX
parity, the optional wide goal kernel (ruling P3-h), the segment drop rule (Review Focus 4) and the evaluation success
criteria."""

import math

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx import nprot
from supermimic_mlx import rotations as rot
from supermimic_mlx.dex.dexgo import env as E
from supermimic_mlx.dex.dexgo import reward as R
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects

WIDTHS = (10.0, 8.0, 6.4, 5.12, 4.1, 3.28, 2.62, 2.0, 1.4, 1.0, 0.7, 0.5)  # the curriculum's kernel widths
CH = {k: i for i, k in enumerate(sc.SENSOR_BODIES)}  # contact channel of each sensor key
GOAL_KEYS = ("G_p", "G_R", "C_p", "C_R", "q_goal")


# ------------------------------------------------------------------ helpers
def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rodrigues(axis, angle):
    """Rotation by angle about axis, with exact cos / sin (no rotation-vector round trip)."""
    a = _unit(axis)
    K = nprot.skew(a)
    return np.eye(3) * math.cos(angle) + math.sin(angle) * K + (1 - math.cos(angle)) * np.outer(a, a)


def _rand_rot(rng, n):
    return nprot.quat_to_mat(_unit(rng.normal(size=(n, 4))))


def _x(q, pC, RC, pW, RW, qd=None, vC=None, wC=None, vW=None, wW=None):
    """A float64 state (N, 76) assembled slice by slice (the layout of reward.unpack)."""
    q = np.atleast_2d(np.asarray(q, np.float64))
    n = q.shape[0]

    def z(v, k):
        return np.zeros((n, k)) if v is None else np.broadcast_to(np.asarray(v, np.float64), (n, k))

    RC = np.broadcast_to(np.asarray(RC, np.float64), (n, 3, 3)).reshape(n, 9)
    RW = np.broadcast_to(np.asarray(RW, np.float64), (n, 3, 3)).reshape(n, 9)
    return np.concatenate((q, z(qd, 20), z(pC, 3), RC, z(vC, 3), z(wC, 3), z(pW, 3), RW, z(vW, 3), z(wW, 3)), -1)


def _goal(rng, n=None):
    shape = () if n is None else (n,)
    k = 1 if n is None else n
    G_R, C_R = _rand_rot(rng, k), _rand_rot(rng, k)
    goal = {"G_p": np.array([0.1, -0.05, 1.1]) + rng.uniform(-0.2, 0.2, (k, 3)), "G_R": G_R,
            "C_p": np.array([0.02, 0.01, 0.09]) + rng.uniform(-0.03, 0.03, (k, 3)), "C_R": C_R,
            "q_goal": rng.uniform(-0.5, 1.2, (k, 20))}  # fmt: skip
    return {key: v.reshape(shape + v.shape[1:]) for key, v in goal.items()}


def _mx(d: dict) -> dict:
    return {k: mx.array(np.asarray(v, np.float32)) for k, v in d.items()}


def _np(a) -> np.ndarray:
    return np.array(a, copy=True)


def _at_goal(goal, n=1):
    """The state that meets the goal exactly: the wrist at H*, the object at C* in it, the fingers at q*."""
    H_p, H_R = R.hand_target_np(goal)
    return _x(np.broadcast_to(goal["q_goal"], (n, 20)), goal["C_p"], goal["C_R"], H_p, H_R)


# ------------------------------------------------------------------ state layout
def test_pack_state_roundtrip():
    """From a DexGoEnv state (a turned wrist moving, the object falling past it): the wrist composed with the object's
    wrist-frame pose gives the object's world pose (1e-6), R_W vC and R_W wC its world velocities, and the joint,
    wrist and velocity channels the state's own values."""
    env = E.DexGoEnv(4, _test_objects()[:1], seed=0, nthread=1, randomize=True, action_frame="wrist")
    rng = np.random.default_rng(0)
    wq = _unit(rng.normal(size=(4, 4)))
    ow = np.concatenate((np.array([[0.4, 0.0, 0.0]] * 4), _unit(rng.normal(size=(4, 4)))), -1)
    centre = np.broadcast_to(sc.WORKSPACE_CENTRE, (4, 3))
    env.reset(np.arange(4), np.zeros(4, np.int64), centre, wq, np.zeros((4, 20)), ow)
    for _ in range(3):
        s = env.step(rng.uniform(-1, 1, (4, 26)))
    x = R.pack_state(s)
    assert x.shape == (4, R.STATE_DIM) and x.dtype == np.float32
    u = R.unpack(x.astype(np.float64))
    assert set(u) == {"q", "qd", "pC", "RC", "vC", "wC", "pW", "RW", "vW", "wW"}
    p_obj = u["pW"] + np.einsum("nij,nj->ni", u["RW"], u["pC"])
    np.testing.assert_allclose(p_obj, s["object_pos"], atol=1e-6)
    q_obj = nprot.mat_to_quat(u["RW"] @ u["RC"])
    sign = np.sign((q_obj * s["object_quat"]).sum(-1, keepdims=True))
    np.testing.assert_allclose(q_obj * sign, s["object_quat"], atol=1e-6)
    v_obj = np.concatenate((np.einsum("nij,nj->ni", u["RW"], u["vC"]), np.einsum("nij,nj->ni", u["RW"], u["wC"])), -1)
    assert np.abs(s["object_vel"]).max() > 0.1  # the object is moving
    np.testing.assert_allclose(v_obj, s["object_vel"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(u["q"], s["finger_q"], atol=1e-6)
    np.testing.assert_allclose(u["qd"], s["finger_qd"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(u["pW"], s["wrist_pos"], atol=1e-6)
    np.testing.assert_allclose(u["RW"], nprot.quat_to_mat(s["wrist_quat"]), atol=1e-6)
    np.testing.assert_allclose(np.concatenate((u["vW"], u["wW"]), -1), s["wrist_vel"], atol=1e-6, rtol=1e-6)
    # unpack only slices: the same on an MLX array
    um = R.unpack(mx.array(x))
    for k, v in u.items():
        np.testing.assert_allclose(_np(um[k]), v, atol=1e-7)


def _random_states(rng, n):
    q = rng.uniform(-0.5, 1.5, (n, 20))
    pC, pW = rng.uniform(-0.1, 0.1, (n, 3)), np.array([0, 0, 1.0]) + rng.uniform(-0.3, 0.3, (n, 3))
    return _x(q, pC, _rand_rot(rng, n), pW, _rand_rot(rng, n), qd=rng.normal(size=(n, 20)),
              vC=rng.normal(0, 0.3, (n, 3)), wC=rng.normal(0, 2, (n, 3)), vW=rng.normal(0, 0.3, (n, 3)),
              wW=rng.normal(0, 1, (n, 3)))  # fmt: skip


def _random_rotvec(rng, n, lo=0.0, hi=0.5):
    return _unit(rng.normal(size=(n, 3))) * rng.uniform(lo, hi, (n, 1))


def test_integrate_difference():
    """On 64 random states with deltas whose rotation parts (object and wrist) reach 0.5 rad (from 0), difference(x,
    integrate(x, d)) = d (1e-5); a world rotation and translation of the wrist pose and velocities of both states
    leaves the delta unchanged (1e-5): the wrist's delta is in the pre-step wrist frame."""
    rng = np.random.default_rng(1)
    n = 64
    x = _random_states(rng, n)
    d = rng.normal(0, 0.05, (n, R.DELTA_DIM))
    d[:, 43:46] = _random_rotvec(rng, n)  # the object's rotation (the dex.mdp channels)
    d[:, 55:58] = _random_rotvec(rng, n)  # the wrist's
    d[:4, 43:46] = d[:4, 55:58] = 0.0  # and none
    assert np.linalg.norm(d[:, 55:58], axis=-1).max() > 0.45
    xm, dm = mx.array(x.astype(np.float32)), mx.array(d.astype(np.float32))
    x1 = R.integrate(xm, dm)
    assert x1.shape == (n, R.STATE_DIM)
    np.testing.assert_allclose(_np(R.difference(xm, x1)), d, atol=1e-5)
    # the wrist channels by hand: p1 = p + R dp, R1 = R exp(dr), v1 = v + R dv, w1 = w + R dw
    u, u1 = R.unpack(x), R.unpack(_np(x1).astype(np.float64))
    np.testing.assert_allclose(u1["pW"], u["pW"] + np.einsum("nij,nj->ni", u["RW"], d[:, 52:55]), atol=1e-5)
    np.testing.assert_allclose(u1["RW"], u["RW"] @ nprot.so3_exp(d[:, 55:58]), atol=1e-5)
    np.testing.assert_allclose(u1["vW"], u["vW"] + np.einsum("nij,nj->ni", u["RW"], d[:, 58:61]), atol=1e-5)
    np.testing.assert_allclose(u1["wW"], u["wW"] + np.einsum("nij,nj->ni", u["RW"], d[:, 61:64]), atol=1e-5)
    np.testing.assert_allclose(_np(R.integrate(xm, mx.zeros((n, R.DELTA_DIM)))), _np(xm), atol=1e-6)

    # world-frame invariance
    def moved(s, Q, t):
        s = s.copy()
        s[:, 58:61] = np.einsum("nij,nj->ni", Q, s[:, 58:61]) + t
        s[:, 61:70] = (Q @ s[:, 61:70].reshape(n, 3, 3)).reshape(n, 9)
        s[:, 70:73] = np.einsum("nij,nj->ni", Q, s[:, 70:73])
        s[:, 73:76] = np.einsum("nij,nj->ni", Q, s[:, 73:76])
        return s

    Q, t = _rand_rot(rng, n), rng.uniform(-1, 1, (n, 3))
    x1n = _np(x1).astype(np.float64)
    a = R.difference(mx.array(moved(x, Q, t).astype(np.float32)), mx.array(moved(x1n, Q, t).astype(np.float32)))
    b = R.difference(xm, mx.array(x1n.astype(np.float32)))
    np.testing.assert_allclose(_np(a), _np(b), atol=1e-5)


# ------------------------------------------------------------------ rotations at and near pi (Review Focus 2)
def test_so3_log_near_pi():
    """Rotations by pi - 1e-7, pi, 1e-9 and 2.0 rad about random axes: |so3_log| is the angle (1e-6) and so3_exp
    inverts it (1e-6) in NumPy, MLX agrees (1e-5; within float32's resolution of pi, +-pi a are both the log), with
    finite MLX gradients; the goal errors built on it do not collapse there: an object turned pi in the hand gives
    eps_rC = pi / s_r and E = pi / s_r, with a finite gradient of E."""
    rng = np.random.default_rng(2)
    for angle in (math.pi - 1e-7, math.pi, 1e-9, 2.0):
        for axis in rng.normal(size=(8, 3)):
            Rm = _rodrigues(axis, angle)
            v = nprot.so3_log(Rm)
            assert abs(np.linalg.norm(v) - angle) < 1e-6, (angle, np.linalg.norm(v))
            np.testing.assert_allclose(nprot.so3_exp(v), Rm, atol=1e-6)
            Rx = mx.array(Rm.astype(np.float32))
            vm = _np(rot.so3_log(Rx)).astype(np.float64)
            err = np.abs(vm - v).max()
            if angle > math.pi - 1e-6:
                err = min(err, np.abs(vm + v).max())
            assert err < 1e-5, (angle, vm, v)
            assert abs(R.rot_angle_np(np.eye(3), Rm) - angle) < 1e-6
            assert abs(_np(R.rot_angle(mx.eye(3), Rx)).item() - angle) < 1e-5

            # gradients through the log and the angle, perturbing the rotation on SO(3)
            def f(dv, Rx=Rx):
                Rp = rot.mm3(Rx, rot.so3_exp(dv))
                return rot.so3_log(Rp).sum() + R.rot_angle(mx.eye(3), Rp)

            g = mx.grad(f)(mx.zeros((3,)))
            assert np.isfinite(_np(g)).all(), (angle, g)

    # E_t at a pi rotation of the object in the hand (the wrist at H*, C_p met, q at q*)
    goal = _goal(rng)
    H_p, H_R = R.hand_target_np(goal)
    for angle in (math.pi - 1e-7, math.pi, math.pi - 1e-3):
        RC = goal["C_R"] @ _rodrigues(rng.normal(size=3), angle)
        x = _x(goal["q_goal"], goal["C_p"], RC, H_p, H_R)
        e = R.errors_np(x, goal)
        assert abs(e["eps_rC"][0] - angle / R.S_R) < 1e-5
        assert abs(R.kernel_error_np(e)[0] - angle / R.S_R) < 1e-5
        xm, mem = mx.array(x.astype(np.float32)), _mx(goal)
        em = R.errors(xm, mem)
        assert abs(_np(em["eps_rC"])[0] - angle / R.S_R) < 1e-4
        assert abs(_np(R.kernel_error(em))[0] - angle / R.S_R) < 1e-4
        g = mx.grad(lambda x_: R.kernel_error(R.errors(x_, mem)).sum())(xm)
        assert np.isfinite(_np(g)).all()


# ------------------------------------------------------------------ encoding and psi
def test_encoding():
    """f(0) = 0 with a finite MLX gradient (1 / (d_0 log(1 + d_max / d_0)) per axis), f(d_max u) = u, |f(10 d_max u)|
    = 1, |f(d_0 u)| = log 2 / log(1 + d_max / d_0); NumPy equals MLX for every ENC group, from 1e-6 d_0 to 10 d_max."""
    pi = math.pi
    assert R.ENC == {"G_p": (0.01, 0.3), "G_r": (0.1, pi), "C_p": (0.001, 0.3), "C_r": (0.01, pi), "H_p": (0.01, 0.3),
                     "H_r": (0.01, pi), "geo": (0.002, 0.15)}  # fmt: skip
    rng = np.random.default_rng(3)
    u = _unit(rng.normal(size=(16, 3)))
    for name, (d0, dmax) in R.ENC.items():
        L = math.log1p(dmax / d0)
        assert np.all(R.encode_np(np.zeros((4, 3)), d0, dmax) == 0)
        assert np.all(_np(R.encode(mx.zeros((4, 3)), d0, dmax)) == 0)
        g = _np(mx.grad(lambda v, d0=d0, dmax=dmax: R.encode(v, d0, dmax).sum())(mx.zeros((3,))))
        assert np.isfinite(g).all()
        np.testing.assert_allclose(g, 1 / (d0 * L), rtol=1e-5)
        np.testing.assert_allclose(R.encode_np(dmax * u, d0, dmax), u, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(R.encode_np(10 * dmax * u, d0, dmax), axis=-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(R.encode_np(d0 * u, d0, dmax), axis=-1), math.log(2) / L, atol=1e-12)
        mag = np.exp(rng.uniform(math.log(1e-6 * d0), math.log(10 * dmax), (256, 1)))
        v = _unit(rng.normal(size=(256, 3))) * mag
        ref = R.encode_np(v, d0, dmax)
        np.testing.assert_allclose(_np(R.encode(mx.array(v.astype(np.float32)), d0, dmax)), ref, atol=1e-5, rtol=1e-5,
                                   err_msg=name)  # fmt: skip
        # the small-|x| series meets the closed form at its threshold
        r = np.array([[0.999e-3 * d0, 0, 0], [1.001e-3 * d0, 0, 0]])
        f = R.encode_np(r, d0, dmax)[:, 0] / r[:, 0]
        np.testing.assert_allclose(f, np.log1p(r[:, 0] / d0) / (r[:, 0] * L), rtol=1e-9)


def test_psi():
    """psi(kappa) = kappa and psi(e kappa) = 2 kappa for both kappas; its derivative is 1 on both sides of kappa; NumPy
    equals MLX."""
    assert (R.KAPPA_P, R.KAPPA_R) == (5.0, 1.5)
    for kappa in (R.KAPPA_P, R.KAPPA_R):
        assert abs(R.psi_np(kappa, kappa) - kappa) < 1e-12
        assert abs(R.psi_np(math.e * kappa, kappa) - 2 * kappa) < 1e-12
        assert abs(R.psi_np(0.5 * kappa, kappa) - 0.5 * kappa) < 1e-12
        for e in (kappa * (1 - 1e-4), kappa, kappa * (1 + 1e-4)):
            g = mx.grad(lambda t, kappa=kappa: R.psi(t, kappa).sum())(mx.array([e], mx.float32))
            assert abs(_np(g)[0] - 1) < 1e-3, (kappa, e, g)
        h = 1e-6
        for e in (kappa - 1e-3, kappa + 1e-3):
            fd = (R.psi_np(e + h, kappa) - R.psi_np(e - h, kappa)) / (2 * h)
            assert abs(fd - 1) < 1e-3
        e = np.linspace(0, 40, 401)
        np.testing.assert_allclose(_np(R.psi(mx.array(e.astype(np.float32)), kappa)), R.psi_np(e, kappa), rtol=1e-6,
                                   atol=1e-6)  # fmt: skip
        assert np.isfinite(_np(mx.grad(lambda t, kappa=kappa: R.psi(t, kappa).sum())(mx.zeros((3,))))).all()


# ------------------------------------------------------------------ errors and reward
def _errors_both(x, goal):
    e = R.errors_np(x, goal)
    em = R.errors(mx.array(x.astype(np.float32)), _mx(goal))
    return e, R.kernel_error_np(e), {k: _np(v) for k, v in em.items()}, _np(R.kernel_error(em))


def test_error_hand_cases():
    """The wrist 2 cm from H* with C = C*: E = 2; 10 cm off: eps_pH = 10 and E = 5 (1 + log 2); the object turned 20 deg
    about its long axis in the hand with the wrist at H*: eps_rC = 2 and E = 2; one joint 15 deg off and another 3 deg
    off: P = 0.05. NumPy and MLX."""
    rng = np.random.default_rng(4)
    goal = _goal(rng)
    H_p, H_R = R.hand_target_np(goal)
    # H* = G* (C*)^-1: the wrist at H* holding the object at C* puts the object at G*
    np.testing.assert_allclose(H_R @ goal["C_R"], goal["G_R"], atol=1e-12)
    np.testing.assert_allclose(H_p + H_R @ goal["C_p"], goal["G_p"], atol=1e-12)
    Hm_p, Hm_R = R.hand_target(_mx(goal))
    np.testing.assert_allclose(_np(Hm_p), H_p, atol=1e-6)
    np.testing.assert_allclose(_np(Hm_R), H_R, atol=1e-6)
    q, C_p, C_R = goal["q_goal"], goal["C_p"], goal["C_R"]
    zero = _errors_both(_at_goal(goal), goal)
    for k in ("eps_pH", "eps_rH", "eps_pC", "eps_rC", "P"):
        assert abs(zero[0][k][0]) < 1e-6 and abs(zero[2][k][0]) < 1e-3, k
    off = _unit(rng.normal(size=3))
    cases = [  # (state, expected errors, expected E)
        (_x(q, C_p, C_R, H_p + 0.02 * off, H_R), {"eps_pH": 2.0}, 2.0),
        (_x(q, C_p, C_R, H_p + 0.10 * off, H_R), {"eps_pH": 10.0}, 5 * (1 + math.log(2))),
        (_x(q, C_p, C_R @ _rodrigues([0, 0, 1], math.radians(20)), H_p, H_R), {"eps_rC": 2.0}, 2.0),
    ]
    dq = np.zeros(20)
    dq[3], dq[11] = math.radians(15), -math.radians(3)
    cases.append((_x(q + dq, C_p, C_R, H_p, H_R), {"P": 0.05}, 0.05))
    for x, want, E_want in cases:
        e, Ek, em, Em = _errors_both(x, goal)
        for k in ("eps_pH", "eps_rH", "eps_pC", "eps_rC", "P"):
            assert abs(e[k][0] - want.get(k, 0.0)) < 1e-6, (k, e[k], want)
            assert abs(em[k][0] - want.get(k, 0.0)) < 1e-3, (k, em[k], want)
        assert abs(Ek[0] - E_want) < 1e-6 and abs(Em[0] - E_want) < 1e-4, (Ek, Em, E_want)


def test_reward_terms():
    """E = sigma gives a kernel of exp(-0.5); tips 1-3 in contact with some link-only contacts: 0.075 x 0.6; all torques
    at 0.5 N m: -0.05; a = 1, a1 = 0, a2 = 1: -7e-4 x 104; drop = 1 adds -30. terms are the REWARD_TERMS and sum to r;
    E_t comes separately. NumPy and MLX."""
    assert (R.W_COVER, R.W_TORQUE, R.W_SMOOTH, R.R_DROP) == (0.075, 0.01, 7e-4, -30.0)
    assert R.REWARD_TERMS == ("kernel", "cover", "torque", "smooth", "drop")
    rng = np.random.default_rng(5)
    goal = _goal(rng)
    H_p, H_R = R.hand_target_np(goal)
    x1 = _x(goal["q_goal"], goal["C_p"], goal["C_R"], H_p + 0.02 * _unit(rng.normal(size=3)), H_R)  # E = 2
    contact = np.zeros((1, 26))
    contact[0, [CH["tip1"], CH["tip2"], CH["tip3"], CH["link4_2"], CH["link5_3"], CH["palm"]]] = 1
    tau, action, a1, a2 = np.full((1, 20), 0.5), np.ones((1, 26)), np.zeros((1, 26)), np.ones((1, 26))
    want = {"kernel": math.exp(-0.5), "cover": 0.075 * 0.6, "torque": -0.05, "smooth": -7e-4 * 104}
    mem = _mx(goal) | {"sigma": mx.array([2.0]), "a1": mx.array(a1, mx.float32), "a2": mx.array(a2, mx.float32)}
    for drop in (0.0, 1.0):
        r, t, E = R.reward_np(x1, goal, 2.0, action, a1, a2, contact, tau, np.array([drop]))
        rm, tm, Em = R.reward(mx.array(x1.astype(np.float32)), mem, mx.array(action, mx.float32),
                              mx.array(contact, mx.float32), mx.array(tau, mx.float32), mx.array([drop]))  # fmt: skip
        w = want | {"drop": -30.0 * drop}
        assert tuple(t) == tuple(tm) == R.REWARD_TERMS
        for k, v in w.items():
            assert abs(t[k][0] - v) < 1e-9, (k, t[k], v)
            assert abs(_np(tm[k])[0] - v) < 1e-4, (k, tm[k], v)
        assert abs(E[0] - 2.0) < 1e-9 and abs(_np(Em)[0] - 2.0) < 1e-4
        total = sum(w.values())
        assert abs(r[0] - total) < 1e-9 and abs(_np(rm)[0] - total) < 1e-4
        assert sum(t[k] for k in R.REWARD_TERMS)[0] == r[0]
    r0 = R.reward_np(x1, goal, 2.0, action, a1, a2, contact, tau, np.array([False]))[0]
    r1 = R.reward_np(x1, goal, 2.0, action, a1, a2, contact, tau, np.array([True]))[0]
    assert abs(r1[0] - r0[0] + 30.0) < 1e-9


def _random_worlds(rng, n):
    """n random worlds around their goals: position errors up to 30 cm, rotation errors anywhere, a third of the hand
    and a third of the in-hand rotation errors within 1e-3 of pi, joints up to 40 deg off; a quarter of the worlds
    (none near pi) twenty times closer to their goals."""
    goal = _goal(rng, n)
    H_p, H_R = R.hand_target_np(goal)
    near = rng.random(n) < 0.3
    close = ~near & (rng.random(n) < 0.35)
    scale = np.where(close, 0.05, 1.0)[:, None]

    def rot_err():
        ang = rng.uniform(0, math.pi, n) * scale[:, 0]
        ang[near] = math.pi - rng.uniform(0, 1e-3, near.sum())
        return np.stack([_rodrigues(a, t) for a, t in zip(rng.normal(size=(n, 3)), ang)]), ang

    dRH, angH = rot_err()
    dRC, angC = rot_err()
    pW = H_p + _unit(rng.normal(size=(n, 3))) * rng.uniform(0, 0.3, (n, 1)) * scale
    pC = goal["C_p"] + _unit(rng.normal(size=(n, 3))) * rng.uniform(0, 0.3, (n, 1)) ** 2 / 0.3 * scale
    q = goal["q_goal"] + rng.uniform(-1, 1, (n, 20)) * math.radians(40) * (rng.random((n, 20)) < 0.5) * scale
    x = _x(q, pC, goal["C_R"] @ dRC, pW, H_R @ dRH, qd=rng.normal(size=(n, 20)), vC=rng.normal(0, 0.1, (n, 3)),
           wC=rng.normal(0, 1, (n, 3)), vW=rng.normal(0, 0.1, (n, 3)), wW=rng.normal(0, 1, (n, 3)))  # fmt: skip
    return x, goal, np.maximum(angH, angC)


def _exact_goal_state(n):
    """float32 states and goals whose errors are exactly zero in float32 (identity rotations, positions computed as
    hand_target computes them): the norms' and the log's gradients at an exact zero."""
    rng = np.random.default_rng(60)
    G_p = rng.uniform(-0.2, 0.2, (n, 3)).astype(np.float32) + np.float32(1.0)
    C_p = rng.uniform(-0.05, 0.05, (n, 3)).astype(np.float32)
    q = rng.uniform(-0.5, 1.2, (n, 20)).astype(np.float32)
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3))
    x = _x(q, C_p, eye, G_p - C_p, eye).astype(np.float32)
    goal = {"G_p": G_p, "G_R": eye, "C_p": C_p, "C_R": eye, "q_goal": q}
    return x, goal


def test_reward_parity():
    """64 random worlds (rotation errors within 1e-3 of pi among them, sigma from the width list, 0/1 contacts, drops
    0/1, random torques and actions): reward_np (float64) equals the MLX reward (float32) within 1e-4 abs + 1e-4 rel,
    in total and per term; the MLX reward's gradient is finite, also at a state meeting the goal exactly."""
    rng = np.random.default_rng(6)
    n = 64
    x1, goal, ang = _random_worlds(rng, n)
    assert (ang > math.pi - 1e-3).sum() >= 10
    sigma = rng.choice(WIDTHS, n)
    action, a1, a2 = rng.uniform(-1, 1, (3, n, 26))
    contact = (rng.random((n, 26)) < 0.3).astype(np.float64)
    tau = np.clip(rng.normal(0, 0.8, (n, 20)), -2, 2)
    drop = (rng.random(n) < 0.3).astype(np.float64)
    r, t, E = R.reward_np(x1, goal, sigma, action, a1, a2, contact, tau, drop)
    assert r.shape == E.shape == (n,) and r.dtype == np.float64
    assert tuple(t) == R.REWARD_TERMS
    np.testing.assert_allclose(sum(t[k] for k in R.REWARD_TERMS), r, rtol=0, atol=1e-12)
    f32 = lambda a: mx.array(np.asarray(a, np.float32))  # noqa: E731
    mem = _mx(goal) | {"sigma": f32(sigma), "a1": f32(a1), "a2": f32(a2)}
    args = (f32(action), f32(contact), f32(tau), f32(drop))
    rm, tm, Em = R.reward(f32(x1), mem, *args)
    assert tuple(tm) == R.REWARD_TERMS
    np.testing.assert_allclose(_np(sum(tm[k] for k in R.REWARD_TERMS)), _np(rm), rtol=0, atol=1e-6)
    assert t["kernel"].min() < 0.05 and t["kernel"].max() > 0.5  # the kernel spans its range
    np.testing.assert_allclose(_np(rm), r, atol=1e-4, rtol=1e-4)
    for k in t:
        np.testing.assert_allclose(_np(tm[k]), t[k], atol=1e-4, rtol=1e-4, err_msg=k)
    np.testing.assert_allclose(_np(Em), E, atol=1e-4, rtol=1e-4)
    # finite gradients with respect to the state and the contact and drop probabilities, also at exactly zero errors
    xz, gz = _exact_goal_state(4)
    ez = R.errors(f32(xz), _mx(gz))
    assert all((_np(v) == 0).all() for v in ez.values()), ez
    memz = _mx(gz) | {"sigma": f32(sigma[:4]), "a1": f32(a1[:4]), "a2": f32(a2[:4])}
    for x, m in ((f32(x1), mem), (f32(xz), memz)):
        k = x.shape[0]
        g = mx.grad(lambda x_, c_, d_, m=m, k=k: R.reward(x_, m, args[0][:k], c_, args[2][:k], d_)[0].sum(),
                    argnums=(0, 1, 2))(x, args[1][:k], args[3][:k])  # fmt: skip
        assert all(np.isfinite(_np(a)).all() for a in g)


def _paper_reward_np(x1, goal, sigma, action, a1, a2, contact, tau, drop):
    """The paper's reward as reward_np computed it before the wide goal kernel (f3381f9), term by term."""
    E = R.kernel_error_np(R.errors_np(x1, goal))
    sigma = np.asarray(sigma, np.float64)
    a, a1, a2, tau = (np.asarray(v, np.float64) for v in (action, a1, a2, tau))
    jerk = a - 2 * a1 + a2
    terms = {"kernel": np.exp(-E * E / (2 * sigma * sigma)),
             "cover": R.W_COVER * np.asarray(contact, np.float64)[..., : R.NUM_TIPS].mean(-1),
             "torque": -R.W_TORQUE * (tau * tau).sum(-1),
             "smooth": -R.W_SMOOTH * (jerk * jerk).sum(-1),
             "drop": R.R_DROP * np.asarray(drop, np.float64)}  # fmt: skip
    return sum(terms[k] for k in R.REWARD_TERMS), terms, E


def _paper_reward_mx(x1, mem, action, contact, tau, drop):
    """The MLX reward before the wide goal kernel (f3381f9), term by term."""
    E = R.kernel_error(R.errors(x1, mem))
    sigma = mem["sigma"]
    jerk = action - 2 * mem["a1"] + mem["a2"]
    terms = {"kernel": mx.exp(-E * E / (2 * sigma * sigma)),
             "cover": R.W_COVER * contact[..., : R.NUM_TIPS].astype(x1.dtype).mean(-1),
             "torque": -R.W_TORQUE * (tau * tau).sum(-1),
             "smooth": -R.W_SMOOTH * (jerk * jerk).sum(-1),
             "drop": R.R_DROP * drop.astype(x1.dtype)}  # fmt: skip
    return sum(terms[k] for k in R.REWARD_TERMS), terms, E


def _kernel_slope(E, sigma, wide):
    """d r_kernel / dE, analytic (float64): -E / sigma^2 exp(-E^2 / 2 sigma^2), with W > 0 averaged with the same of W."""
    E, sigma = np.asarray(E, np.float64), np.asarray(sigma, np.float64)
    d = -E / sigma**2 * np.exp(-E * E / (2 * sigma**2))
    return (d - E / wide**2 * np.exp(-E * E / (2 * wide**2))) / 2 if wide > 0 else d


def test_goal_kernel_wide():
    """Ruling P3-h, the wide goal kernel (--goal_kernel_wide W). Off (W = 0, the default): reward_np and the MLX reward
    are bit for bit the paper's reward as reward.py computed it before the option (64 random worlds: r, every term, E).
    On (W = 4): the goal term is (exp(-E^2 / 2 sigma^2) + exp(-E^2 / 2 W^2)) / 2 (NumPy 1e-12, MLX 1e-6), exactly 1 at
    E = 0, every other term and E bit for bit as off. The MLX goal kernel's derivative in E is the analytic one (on and
    off), and the reward's gradient in x1 is that derivative times E's (x1 reaches the reward only through E). At
    sigma 0.5 and E = 7 the paper's kernel has no slope left, the wide one's ~0.047. Widths below 0, NaN or infinite
    are errors."""
    rng = np.random.default_rng(61)
    n, W = 64, 4.0
    x1, goal, _ = _random_worlds(rng, n)
    sigma = rng.choice(WIDTHS, n)
    action, a1, a2 = rng.uniform(-1, 1, (3, n, 26))
    contact = (rng.random((n, 26)) < 0.3).astype(np.float64)
    tau = np.clip(rng.normal(0, 0.8, (n, 20)), -2, 2)
    drop = (rng.random(n) < 0.3).astype(np.float64)
    args = (x1, goal, sigma, action, a1, a2, contact, tau, drop)
    # off: the paper's reward, bit for bit (the default and W = 0)
    r_ref, t_ref, E_ref = _paper_reward_np(*args)
    for out in (R.reward_np(*args), R.reward_np(*args, wide=0.0)):
        r, t, E = out
        np.testing.assert_array_equal(r, r_ref)
        np.testing.assert_array_equal(E, E_ref)
        for k in R.REWARD_TERMS:
            np.testing.assert_array_equal(t[k], t_ref[k], err_msg=k)
    f32 = lambda a: mx.array(np.asarray(a, np.float32))  # noqa: E731
    mem = _mx(goal) | {"sigma": f32(sigma), "a1": f32(a1), "a2": f32(a2)}
    xm, margs = f32(x1), (f32(action), f32(contact), f32(tau), f32(drop))
    rm_ref, tm_ref, Em_ref = _paper_reward_mx(xm, mem, *margs)
    for out in (R.reward(xm, mem, *margs), R.reward(xm, mem, *margs, wide=0.0)):
        rm, tm, Em = out
        np.testing.assert_array_equal(_np(rm), _np(rm_ref))
        np.testing.assert_array_equal(_np(Em), _np(Em_ref))
        for k in R.REWARD_TERMS:
            np.testing.assert_array_equal(_np(tm[k]), _np(tm_ref[k]), err_msg=k)
    # on: the mean of the two kernels; the other terms and E as off
    r4, t4, E4 = R.reward_np(*args, wide=W)
    np.testing.assert_array_equal(E4, E_ref)
    want = (np.exp(-(E_ref**2) / (2 * sigma**2)) + np.exp(-(E_ref**2) / (2 * W**2))) / 2
    np.testing.assert_allclose(t4["kernel"], want, rtol=0, atol=1e-12)
    np.testing.assert_allclose(R.goal_kernel_np(E_ref, sigma, W), want, rtol=0, atol=1e-12)
    for k in R.REWARD_TERMS[1:]:
        np.testing.assert_array_equal(t4[k], t_ref[k], err_msg=k)
    np.testing.assert_allclose(r4 - r_ref, want - t_ref["kernel"], rtol=0, atol=1e-12)
    assert np.abs(want - t_ref["kernel"]).max() > 0.1  # the wide kernel changes the reward here
    rm4, tm4, Em4 = R.reward(xm, mem, *margs, wide=W)
    np.testing.assert_array_equal(_np(Em4), _np(Em_ref))
    E32 = _np(Em_ref).astype(np.float64)
    want32 = (np.exp(-(E32**2) / (2 * sigma.astype(np.float32).astype(np.float64) ** 2)) + np.exp(-(E32**2) / 32)) / 2
    np.testing.assert_allclose(_np(tm4["kernel"]), want32, rtol=0, atol=1e-6)
    for k in R.REWARD_TERMS[1:]:
        np.testing.assert_array_equal(_np(tm4[k]), _np(tm_ref[k]), err_msg=k)
    np.testing.assert_allclose(_np(rm4), r4, atol=1e-4, rtol=1e-4)  # NumPy / MLX parity with the option on
    # the same maximum 1 at E = 0
    xz, gz = _exact_goal_state(4)
    memz = _mx(gz) | {"sigma": f32([0.5, 0.7, 2.0, 10.0]), "a1": f32(a1[:4]), "a2": f32(a2[:4])}
    tz = R.reward(f32(xz), memz, *(m[:4] for m in margs), wide=W)[1]["kernel"]
    np.testing.assert_array_equal(_np(tz), 1.0)
    assert (R.goal_kernel_np(np.zeros(4), [0.5, 0.7, 2.0, 10.0], W) == 1.0).all()
    # dr_kernel / dE: the analytic derivative, on and off
    E_grid = np.linspace(0, 30, 61)
    for s in (0.5, 0.7, 2.0, 10.0):
        for w in (0.0, W):
            g = mx.grad(lambda e, s=s, w=w: R.goal_kernel(e, s, w).sum())(f32(E_grid))
            np.testing.assert_allclose(_np(g), _kernel_slope(E_grid, s, w), rtol=1e-5, atol=1e-7, err_msg=f"{s} {w}")
    # the reward's gradient in x1: dr/dE x dE/dx1, row by row
    gE = _np(mx.grad(lambda x: R.kernel_error(R.errors(x, mem)).sum())(xm)).astype(np.float64)
    for w in (0.0, W):
        gr = _np(mx.grad(lambda x, w=w: R.reward(x, mem, *margs, wide=w)[0].sum())(xm)).astype(np.float64)
        chain = _kernel_slope(E32, sigma.astype(np.float32), w)[:, None] * gE
        assert np.isfinite(gr).all() and np.abs(chain).max() > 0.1
        np.testing.assert_allclose(gr, chain, rtol=1e-4, atol=1e-5 * np.abs(chain).max(), err_msg=f"wide {w}")
    # the motivation: no slope at the narrow widths away from the goal, the wide kernel's pull
    s_paper = abs(_kernel_slope(7.0, 0.5, 0.0))
    s_wide = abs(_np(mx.grad(lambda e: R.goal_kernel(e, 0.5, W).sum())(f32([7.0])))[0])
    assert s_paper < 1e-30 and abs(s_wide - 0.0473) < 1e-3, (s_paper, s_wide)
    # the width's checks
    assert R.check_wide(0) == 0.0 and R.check_wide(4) == 4.0 and isinstance(R.check_wide(4), float)
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="goal_kernel_wide"):
            R.check_wide(bad)


def test_torque_weight():
    """Ruling P3-t, --torque_weight: the default and an explicit 0.01 (the paper's W_TORQUE) are bit for bit the reward
    as before the option, in reward_np and the MLX reward; 0.0025 scales the torque term by exactly 0.25 and leaves
    every other term and E alone; 0 removes the term; negative, NaN and infinite weights are errors."""
    rng = np.random.default_rng(62)
    n = 32
    x1, goal, _ = _random_worlds(rng, n)
    sigma = rng.choice(WIDTHS, n)
    action, a1, a2 = rng.uniform(-1, 1, (3, n, 26))
    contact = (rng.random((n, 26)) < 0.3).astype(np.float64)
    tau = np.clip(rng.normal(0, 0.8, (n, 20)), -2, 2)
    drop = (rng.random(n) < 0.3).astype(np.float64)
    args = (x1, goal, sigma, action, a1, a2, contact, tau, drop)
    assert R.W_TORQUE == 0.01
    r_ref, t_ref, E_ref = _paper_reward_np(*args)
    for out in (R.reward_np(*args), R.reward_np(*args, torque_weight=0.01)):
        np.testing.assert_array_equal(out[0], r_ref)
        np.testing.assert_array_equal(out[2], E_ref)
        for k in R.REWARD_TERMS:
            np.testing.assert_array_equal(out[1][k], t_ref[k], err_msg=k)
    f32 = lambda a: mx.array(np.asarray(a, np.float32))  # noqa: E731
    mem = _mx(goal) | {"sigma": f32(sigma), "a1": f32(a1), "a2": f32(a2)}
    xm, margs = f32(x1), (f32(action), f32(contact), f32(tau), f32(drop))
    rm_ref, tm_ref, _ = _paper_reward_mx(xm, mem, *margs)
    for out in (R.reward(xm, mem, *margs), R.reward(xm, mem, *margs, torque_weight=0.01)):
        np.testing.assert_array_equal(_np(out[0]), _np(rm_ref))
        for k in R.REWARD_TERMS:
            np.testing.assert_array_equal(_np(out[1][k]), _np(tm_ref[k]), err_msg=k)
    assert np.abs(t_ref["torque"]).min() > 0
    for w in (0.0025, 0.0):
        r, t, E = R.reward_np(*args, torque_weight=w)
        np.testing.assert_array_equal(E, E_ref)
        np.testing.assert_allclose(t["torque"], t_ref["torque"] * (w / 0.01), rtol=1e-12, atol=0)
        for k in R.REWARD_TERMS:
            if k != "torque":
                np.testing.assert_array_equal(t[k], t_ref[k], err_msg=k)
        np.testing.assert_allclose(r - r_ref, t["torque"] - t_ref["torque"], rtol=0, atol=1e-12)
        rm, tm, _ = R.reward(xm, mem, *margs, torque_weight=w)
        np.testing.assert_allclose(_np(tm["torque"]), _np(tm_ref["torque"]) * (w / 0.01), rtol=1e-6, atol=0)
        for k in R.REWARD_TERMS:
            if k != "torque":
                np.testing.assert_array_equal(_np(tm[k]), _np(tm_ref[k]), err_msg=k)
    assert (R.reward_np(*args, torque_weight=0.0)[1]["torque"] == 0).all()
    assert R.check_torque_weight(0) == 0.0 and R.check_torque_weight(0.0025) == 0.0025
    assert isinstance(R.check_torque_weight(1), float)
    for bad in (-0.01, math.nan, math.inf):
        with pytest.raises(ValueError, match="torque_weight"):
            R.check_torque_weight(bad)
        with pytest.raises(ValueError, match="torque_weight"):
            R.reward_np(*args, torque_weight=bad)
        with pytest.raises(ValueError, match="torque_weight"):
            R.reward(xm, mem, *margs, torque_weight=bad)


def test_drop_penalty():
    """Ruling P3-u, --drop_penalty: the default and an explicit -30 (R_DROP, the paper's) are bit for bit the reward as
    before the option, in reward_np and the MLX reward; -90 triples the drop term and leaves every other term and E
    alone; 0 removes it; positive, NaN and infinite penalties are errors."""
    rng = np.random.default_rng(63)
    n = 32
    x1, goal, _ = _random_worlds(rng, n)
    sigma = rng.choice(WIDTHS, n)
    action, a1, a2 = rng.uniform(-1, 1, (3, n, 26))
    contact = (rng.random((n, 26)) < 0.3).astype(np.float64)
    tau = np.clip(rng.normal(0, 0.8, (n, 20)), -2, 2)
    drop = (rng.random(n) < 0.3).astype(np.float64)
    drop[:2] = (0.0, 1.0)
    drop[2:6] = rng.random(4)  # probabilities, as in imagination
    args = (x1, goal, sigma, action, a1, a2, contact, tau, drop)
    assert R.R_DROP == -30.0
    r_ref, t_ref, E_ref = _paper_reward_np(*args)
    for out in (R.reward_np(*args), R.reward_np(*args, drop_penalty=-30.0)):
        np.testing.assert_array_equal(out[0], r_ref)
        np.testing.assert_array_equal(out[2], E_ref)
        for k in R.REWARD_TERMS:
            np.testing.assert_array_equal(out[1][k], t_ref[k], err_msg=k)
    f32 = lambda a: mx.array(np.asarray(a, np.float32))  # noqa: E731
    mem = _mx(goal) | {"sigma": f32(sigma), "a1": f32(a1), "a2": f32(a2)}
    xm, margs = f32(x1), (f32(action), f32(contact), f32(tau), f32(drop))
    rm_ref, tm_ref, _ = _paper_reward_mx(xm, mem, *margs)
    for out in (R.reward(xm, mem, *margs), R.reward(xm, mem, *margs, drop_penalty=-30.0)):
        np.testing.assert_array_equal(_np(out[0]), _np(rm_ref))
        for k in R.REWARD_TERMS:
            np.testing.assert_array_equal(_np(out[1][k]), _np(tm_ref[k]), err_msg=k)
    assert np.abs(t_ref["drop"]).min() == 0 and np.abs(t_ref["drop"]).max() > 0
    for pen in (-90.0, 0.0):
        r, t, E = R.reward_np(*args, drop_penalty=pen)
        np.testing.assert_array_equal(E, E_ref)
        np.testing.assert_allclose(t["drop"], t_ref["drop"] * (pen / -30.0), rtol=1e-12, atol=0)
        for k in R.REWARD_TERMS:
            if k != "drop":
                np.testing.assert_array_equal(t[k], t_ref[k], err_msg=k)
        np.testing.assert_allclose(r - r_ref, t["drop"] - t_ref["drop"], rtol=0, atol=1e-12)
        rm, tm, _ = R.reward(xm, mem, *margs, drop_penalty=pen)
        np.testing.assert_allclose(_np(tm["drop"]), _np(tm_ref["drop"]) * (pen / -30.0), rtol=1e-6, atol=0)
        for k in R.REWARD_TERMS:
            if k != "drop":
                np.testing.assert_array_equal(_np(tm[k]), _np(tm_ref[k]), err_msg=k)
    assert (R.reward_np(*args, drop_penalty=0.0)[1]["drop"] == 0).all()
    assert R.check_drop_penalty(0) == 0.0 and R.check_drop_penalty(-90) == -90.0
    assert isinstance(R.check_drop_penalty(-1), float)
    for bad in (30.0, 1e-9, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="drop_penalty"):
            R.check_drop_penalty(bad)
        with pytest.raises(ValueError, match="drop_penalty"):
            R.reward_np(*args, drop_penalty=bad)
        with pytest.raises(ValueError, match="drop_penalty"):
            R.reward(xm, mem, *margs, drop_penalty=bad)


# ------------------------------------------------------------------ drop rule (Review Focus 4)
def _x_obj(pC):
    """A state that differs only in the object's wrist-frame position."""
    pC = np.atleast_2d(np.asarray(pC, np.float64))
    return _x(np.zeros((len(pC), 20)), pC, np.eye(3), [0, 0, 1.0], np.eye(3))


def test_drop_rule():
    """The object 14 cm from the anchor: no drop; 16 cm off the [anchor, C*_p] segment: drop; C*_p 20 cm from the
    anchor with the object at the target or at the segment's midpoint: no drop (a type change that moves the object
    more than 15 cm in the wrist frame is no drop); 9 steps without contact: no drop, the 10th: drop, any contact resets
    the count. The soft rule: 0.5 at exactly 15 cm and at nc1 = 9.5, < 0.05 and > 0.95 three temperatures either side;
    sigmoid(-+2) (0.12, 0.88) at 9 and 10 steps without contact (ruling T2-b: temperature 0.25 steps); with 0/1 contacts
    its nc1 equals no_contact_np."""
    assert (R.DROP_DIST, R.DROP_NO_CONTACT, R.SOFT_DIST_TEMP, R.SOFT_NC_TEMP) == (0.15, 10, 0.005, 0.25)
    a = np.array([0.02, 0.0, 0.08])
    ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    nc0 = np.zeros(1)

    def drop(pC, C_p, nc=nc0):
        return bool(R.drop_np(_x_obj(pC), a, C_p, nc)[0])

    assert not drop(a + 0.14 * _unit([1, 2, -1]), a)
    assert drop(a + 0.16 * _unit([1, 2, -1]), a)
    C_p = a + 0.20 * ex
    assert drop(a + 0.10 * ex + 0.16 * ey, C_p)  # 16 cm off the segment's middle
    assert drop(C_p + 0.16 * ex, C_p)  # 16 cm beyond its end
    assert drop(a - 0.16 * ex, C_p)  # and before its start
    assert not drop(C_p, C_p)  # at the target, 20 cm from the anchor
    assert not drop(a + 0.10 * ex, C_p)  # at the midpoint
    assert not drop(a + 0.10 * ex + 0.14 * ey, C_p)
    assert abs(R.seg_distance(C_p, a, C_p)) < 1e-9
    assert abs(R.seg_distance(a + 0.1 * ex + 0.14 * ey, a, C_p) - 0.14) < 1e-9
    # NumPy and MLX segment distances agree, also for a degenerate segment
    rng = np.random.default_rng(7)
    p, s0, s1 = rng.uniform(-0.2, 0.2, (3, 64, 3))
    s1[:8] = s0[:8]
    dm = R.seg_distance(*(mx.array(v, mx.float32) for v in (p, s0, s1)))
    np.testing.assert_allclose(_np(dm), R.seg_distance(p, s0, s1), atol=1e-6)
    # mixed arguments: MLX, the NumPy ones converted to the MLX argument's dtype
    for i in range(3):
        dmix = R.seg_distance(*(mx.array(v, mx.float32) if j == i else v for j, v in enumerate((p, s0, s1))))
        assert isinstance(dmix, mx.array) and dmix.dtype == mx.float32
        np.testing.assert_allclose(_np(dmix), _np(dm), atol=1e-7)
    # the no-contact counter
    none = np.zeros((1, 26))
    nc = nc0
    for k in range(1, 10):
        nc = R.no_contact_np(nc, none)
        assert nc[0] == k and not drop(a, a, nc)
    nc = R.no_contact_np(nc, none)
    assert nc[0] == 10 and drop(a, a, nc)
    for ch in range(26):
        c = np.zeros((1, 26))
        c[0, ch] = 1
        assert R.no_contact_np(np.array([7.0]), c)[0] == 0
        assert R.no_contact_np(np.array([7.0]), c.astype(bool))[0] == 0

    # the soft rule
    def soft(pC, nc, p=None, C_p=a):
        mem = {"anchor": mx.array(a[None], mx.float32), "C_p": mx.array(np.asarray(C_p)[None], mx.float32),
               "no_contact": mx.array([nc], mx.float32)}  # fmt: skip
        p = mx.zeros((1, 26)) if p is None else p
        d, nc1 = R.soft_drop(mx.array(_x_obj(pC).astype(np.float32)), mem, p)
        return _np(d)[0], _np(nc1)[0]

    u = _unit([1, -1, 2])
    assert abs(soft(a + 0.15 * u, 0)[0] - 0.5) < 1e-4
    assert soft(a + (0.15 - 3 * 0.005) * u, 0)[0] < 0.05
    assert soft(a + (0.15 + 3 * 0.005) * u, 0)[0] > 0.95
    assert abs(soft(a, 8.5)[0] - 0.5) < 1e-4 and abs(soft(a, 8.5)[1] - 9.5) < 1e-6
    assert soft(a, 7.75)[0] < 0.05  # nc1 = 8.75
    assert soft(a, 9.25)[0] > 0.95  # nc1 = 10.25
    assert abs(soft(a, 8.0)[0] - 1 / (1 + math.exp(2))) < 1e-4  # 9 steps without contact: 0.12 (the hard rule: none)
    assert abs(soft(a, 9.0)[0] - 1 / (1 + math.exp(-2))) < 1e-4  # 10 steps: 0.88 (the hard rule: a drop)
    assert soft(C_p, 0, C_p=C_p)[0] < 1e-6 and soft(a + 0.1 * ex, 0, C_p=C_p)[0] < 1e-6  # the segment, soft too
    nc = rng.integers(0, 13, 256).astype(np.float64)
    contact = (rng.random((256, 26)) < 0.05).astype(np.float64)
    mem = {"anchor": mx.zeros((256, 3)), "C_p": mx.zeros((256, 3)), "no_contact": mx.array(nc, mx.float32)}
    _, nc1 = R.soft_drop(mx.array(np.tile(_x_obj(a), (256, 1)).astype(np.float32)), mem, mx.array(contact, mx.float32))
    np.testing.assert_allclose(_np(nc1), R.no_contact_np(nc, contact), atol=1e-6)
    assert (R.no_contact_np(nc, contact) == 0).any() and (R.no_contact_np(nc, contact) > 0).any()
    # gradients are finite, also with the object exactly at the anchor and C*_p at the anchor
    mem2 = {k: v[:2] for k, v in mem.items()}
    x0 = mx.array(np.tile(_x_obj(np.zeros(3)), (2, 1)).astype(np.float32))
    g = mx.grad(lambda x_, p_: R.soft_drop(x_, mem2, p_)[0].sum(), argnums=(0, 1))(x0, mx.full((2, 26), 0.3))
    assert all(np.isfinite(_np(v)).all() for v in g)


# ------------------------------------------------------------------ success
def _eval_case(goal, pos=0.004, ang=4.0, P=0.4, fingers=("tip1", "link2_3"), v=0.019, w=0.39, g_pos=None, c_ang=None,
               rng=None):  # fmt: skip
    """A state whose object is pos / ang off G* (world) and off C* (in the wrist frame), joints at P, the given contact
    channels, the object moving at v and w (world)."""
    rng = rng or np.random.default_rng(8)
    g_pos = pos if g_pos is None else g_pos
    c_ang = ang if c_ang is None else c_ang
    pC = goal["C_p"] + pos * _unit(rng.normal(size=3))
    RC = goal["C_R"] @ _rodrigues(rng.normal(size=3), math.radians(c_ang))
    pO = goal["G_p"] + g_pos * _unit(rng.normal(size=3))
    RO = goal["G_R"] @ _rodrigues(rng.normal(size=3), math.radians(ang))
    RW = RO @ RC.T
    pW = pO - RW @ pC
    dq = math.radians(5) + math.radians(10) * math.sqrt(P)
    q = goal["q_goal"] + dq * np.sign(rng.normal(size=20))
    x = _x(q, pC, RC, pW, RW, vC=RW.T @ (v * _unit(rng.normal(size=3))), wC=RW.T @ (w * _unit(rng.normal(size=3))))
    contact = np.zeros((1, 26), bool)
    contact[0, [CH[f] for f in fingers]] = True
    return x, contact


def test_eval_criteria():
    """Default passes at 4 mm / 4 deg / P 0.4 / 2 fingers / 1.9 cm/s / 0.39 rad/s and fails, one condition at a time, at
    G position 6 mm, C angle 6 deg, P 0.6, one finger only, 2.1 cm/s and 0.41 rad/s; relaxed passes at 8 mm / 8 deg /
    P 0.9 and fails at 11 mm."""
    assert R.SUCCESS_STEPS == 5
    assert R.EVAL_CRITERIA == {"default": (0.005, math.radians(5), 0.5), "relaxed": (0.010, math.radians(10), 1.0)}
    assert (R.EVAL_MIN_FINGERS, R.EVAL_MAX_V, R.EVAL_MAX_W) == (2, 0.02, 0.4)
    goal = _goal(np.random.default_rng(9))
    D, X = R.EVAL_CRITERIA["default"], R.EVAL_CRITERIA["relaxed"]

    def ok(criteria, **kw):
        x, contact = _eval_case(goal, **kw)
        return bool(R.eval_ok_np(x, goal, contact, criteria)[0])

    assert ok(D)
    assert ok("default")
    assert not ok(D, g_pos=0.006)
    assert not ok(D, c_ang=6.0)
    assert not ok(D, P=0.6)
    assert not ok(D, fingers=("tip1", "link1_4", "palm"))  # one finger (its tip and a link) and the palm
    assert not ok(D, v=0.021)
    assert not ok(D, w=0.41)
    assert ok(X, pos=0.008, ang=8.0, P=0.9)
    assert not ok(X, pos=0.011, ang=8.0, P=0.9)
    assert not ok(X, pos=0.008, g_pos=0.011, ang=8.0, P=0.9)
    # fingers: a tip or any of its links
    c = np.zeros((4, 26), bool)
    c[1, CH["link3_2"]] = True
    c[2, [CH["tip1"], CH["link1_3"], CH["palm"]]] = True
    c[3, [CH["tip2"], CH["link3_4"], CH["link4_2"], CH["link5_1"], CH["link5_2"]]] = True
    np.testing.assert_array_equal(R.fingers_in_contact_np(c), [0, 1, 1, 4])
