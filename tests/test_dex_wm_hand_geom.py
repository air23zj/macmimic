"""`--wm_hand_geom`: the world model also gets the hand's points (the cage bodies' origins: palm, finger links 1-4, and
the five fingertip sites) relative to the cube's center in the cube's body frame. Contacts drive the cube's rotation
(most of the world model's error) and depend on where the hand is against the cube's faces; from joint angles and the
cube pose alone the network has to learn the hand's kinematics and this transform. Off by default (upstream's inputs)."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.learner import Learner, LearnerCfg, cube_rotations, hand_in_cube, relabel_cube
from supermimic_mlx.dex.sim import DexEnv


def _setup(n=4):
    env = DexEnv(n, seed=1)
    return env, mx.array(env.state()), env.aux(), mx.array(env.xi)


def test_points_in_the_cube_frame():
    env, x, _, _ = _setup()
    task = env.task
    g = np.array(hand_in_cube(task, x)).reshape(x.shape[0], -1, 3)
    fk = task.kin.forward(x[..., :20])
    tip = np.array(task.kin.site(fk, task.tip_sites[2])[0])
    xn = np.array(x)
    p, R = xn[:, 40:43], xn[:, 43:52].reshape(-1, 3, 3)
    n_cage = len(task.cage_idx)
    assert g.shape[1] == n_cage + 5
    for b in range(x.shape[0]):
        np.testing.assert_allclose(g[b, 0], R[b].T @ (0.0 - p[b]), atol=1e-5)  # the palm's origin (0 in the palm frame)
        np.testing.assert_allclose(g[b, n_cage + 2], R[b].T @ (tip[b] - p[b]), atol=1e-5)


def test_relabeling_the_cube_rotates_the_points():
    """Under the cube symmetry (R -> R S) every point's body-frame coordinates become S^T times the old ones."""
    _, x, _, _ = _setup()
    task = _setup()[0].task
    S = mx.array(cube_rotations()[[3, 7, 11, 20]])
    a = np.array(hand_in_cube(task, x)).reshape(4, -1, 3)
    b = np.array(hand_in_cube(task, relabel_cube(x, S))).reshape(4, -1, 3)
    Sn = np.array(S)
    np.testing.assert_allclose(b, np.einsum("bkj,bnk->bnj", Sn, a), atol=1e-5)


def test_the_flag_adds_the_points_and_a_given_fk_is_the_same():
    env, x, aux, xi = _setup()
    u = mx.zeros((4, 20))
    off = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8)), seed=0)
    on = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8), wm_hand_geom=True), seed=0)
    k = 3 * (len(env.task.cage_idx) + 5)
    assert on.wm_in == off.wm_in + k
    a, b = off.wm_inputs(x, xi, aux, u), on.wm_inputs(x, xi, aux, u)
    assert b.shape[-1] == on.wm_in
    np.testing.assert_allclose(np.array(b[..., -20 - k:-20]), np.array(hand_in_cube(env.task, x)), atol=1e-6)
    np.testing.assert_allclose(np.array(b[..., :-20 - k]), np.array(a[..., :-20]), atol=0)
    c = on.wm_inputs(x, xi, aux, u, fk=env.task.fk(x))  # the rollout passes the state's kinematics it already has
    np.testing.assert_allclose(np.array(c), np.array(b), atol=1e-6)
    x1, _ = on.wm(x, b)
    assert x1.shape == x.shape


def test_reusing_the_heads_kinematics_keeps_the_loss():
    """--wm_geom_reuse_fk changes only which gradients the hand's points carry (a push moves only the cube's
    velocities, so the previous predicted state's joint angles are the next input's): the loss value is the same."""
    env, _, _, _ = _setup(8)
    cfg = dict(wm_hidden=(16, 16, 16), wm_window=4, wm_batch=8, wm_hand_geom=True)
    a = Learner(env.task, env.xi.shape[1], LearnerCfg(**cfg), seed=0)
    b = Learner(env.task, env.xi.shape[1], LearnerCfg(**cfg, wm_geom_reuse_fk=True), seed=0)
    recs = [env.step(mx.array(np.random.default_rng(i).uniform(-1, 1, (8, 20)).astype(np.float32))) for i in range(4)]
    w = {k: mx.array(np.stack([r[0][k] for r in recs], 1)) for k in ("x", "x1", "u", "c", "action", "m", "aux", "push", "contact")}
    w["xi"] = mx.array(env.xi)
    w["mask"] = mx.ones((8, 4))
    # the last predicted layer is zero at init: perturb it so the predicted joint angles move and the FK matters
    last = a.wm.net.layers[-1]
    last.weight = mx.random.normal(last.weight.shape, key=mx.random.key(3)) * 0.05
    b.wm.update(a.wm.parameters())
    kin, calls = env.task.kin, []
    fwd = kin.forward
    kin.forward = lambda *args, **kw: calls.append(1) or fwd(*args, **kw)
    try:
        la = a._wm_loss(w, None)[0]
        n_full, calls[:] = len(calls), []
        lb = b._wm_loss(w, None)[0]
        n_reuse = len(calls)
    finally:
        kin.forward = fwd
    np.testing.assert_allclose(float(la), float(lb), rtol=1e-5)
    assert n_full - n_reuse == 4 - 1  # the inputs: a pass per step, or step 0 only (the head and true features: the same)
