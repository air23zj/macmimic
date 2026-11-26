"""`--wm_kin_prior`: the world model predicts the velocity changes as before, and the changes of the joint angles, the
cube's position and its orientation as the kinematic integral of the old and new velocities (the palm is fixed within an
episode, so in the palm frame dq/dt = qd, dp/dt = v, dR/dt = [w]x R) plus a learned residual. Off by default."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.learner import Learner, LearnerCfg, cube_rotations, relabel_cube
from supermimic_mlx.dex.mdp import difference, so3_exp, unpack
from supermimic_mlx.dex.networks import WorldModel, kinematic_delta
from supermimic_mlx.dex.sim import DexEnv

POS = np.r_[0:20, 40:46]  # dq, dp, rotation vector: the integrated channels of a delta


def _transitions(n_env=8, steps=60, seed=3):
    """Recorded (x, x1) pairs of random-action steps after the controller's warm-up."""
    env = DexEnv(n_env, seed=seed)
    r = np.random.default_rng(seed)
    xs, x1s = [], []
    for t in range(steps):
        rec, _ = env.step(mx.array(r.uniform(-1, 1, (n_env, 20)).astype(np.float32)))
        if t >= env.task.warmup_steps + 2:
            ok = ~rec["done"]
            xs.append(rec["x"][ok]), x1s.append(rec["x1"][ok])
    return env, mx.array(np.concatenate(xs)), mx.array(np.concatenate(x1s))


def test_the_prior_explains_most_of_the_integrated_channels_on_simulator_data():
    env, x, x1 = _transitions()
    d = difference(x, x1)
    k = kinematic_delta(x, d, env.task.dt, env.task.substeps)
    d, k = np.array(d), np.array(k)
    for name, sl in (("joint angles", np.s_[:20]), ("cube position", np.s_[40:43]), ("cube rotation", np.s_[43:46])):
        resid = np.sqrt(((d[:, sl] - k[:, sl]) ** 2).mean())
        raw = np.sqrt((d[:, sl] ** 2).mean())
        assert raw > 0 and resid < 0.35 * raw, (name, resid, raw)
    # the velocity channels are the given delta's own
    np.testing.assert_array_equal(k[:, 20:40], d[:, 20:40])
    np.testing.assert_array_equal(k[:, 46:], d[:, 46:])


def test_a_zero_network_output_integrates_the_state_velocities():
    env, x, _ = _transitions(n_env=4, steps=30)
    wm = WorldModel(10, 4, (8, 8, 8), kin_prior=(env.task.dt, env.task.substeps))
    x1, _ = wm(x, mx.zeros((x.shape[0], 10)))  # fresh: zero last layer, delta normalizer at mean 0 / std 1
    q, qd, p, R, v, w = unpack(x)
    q1, qd1, p1, R1, v1, w1 = unpack(x1)
    dt = env.task.dt
    np.testing.assert_allclose(np.array(q1), np.array(q + dt * qd), atol=1e-6)
    np.testing.assert_allclose(np.array(p1), np.array(p + dt * v), atol=1e-6)
    np.testing.assert_allclose(np.array(R1), np.array(so3_exp(dt * w) @ R), atol=1e-5)  # palm-frame w turns R on the left
    np.testing.assert_array_equal(np.array(qd1), np.array(qd))


def test_relabeling_the_cube_commutes_with_the_prior():
    env, x, x1 = _transitions(n_env=4, steps=30)
    S = mx.array(cube_rotations()[np.arange(x.shape[0]) % 24])
    d = difference(x, x1)
    a = np.array(kinematic_delta(x, d, env.task.dt, env.task.substeps))
    b = np.array(kinematic_delta(relabel_cube(x, S), difference(relabel_cube(x, S), relabel_cube(x1, S)), env.task.dt,
                                 env.task.substeps))
    # positions and velocities are palm-frame (unchanged); the body-frame rotation increment turns by S^T
    np.testing.assert_allclose(b[:, :43], a[:, :43], atol=1e-5)
    np.testing.assert_allclose(b[:, 43:46], np.einsum("bji,bj->bi", np.array(S), a[:, 43:46]), atol=1e-5)


def test_the_flag_reaches_the_learners_world_model_and_is_off_by_default():
    env = DexEnv(2, seed=1)
    off = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8)), seed=0)
    on = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(8, 8, 8), wm_kin_prior=True), seed=0)
    assert off.wm.kin_prior is None
    assert on.wm.kin_prior == (env.task.dt, env.task.substeps)
