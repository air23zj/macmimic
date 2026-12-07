"""DexGO's world-model learner (supermimic_mlx.dex.dexgo.learner.DexGoLearner): its network sizes and the world
model's input layout, the world-model inputs' invariance to a rotation of the world (Review Focus 1), one imagined
step against the simulator's record (executed action, reward, next observation), the goal held over the horizon, the
soft drop rule in imagination, the imagined force pulses, one finite update on a short replay, and the options it
rejects, the termination head's invariant input and true branch (rulings T7-a, T7-b), the world-model update's
handling of non-finite records, and the policy update's diagnostics (the objective by part, ruling P3-i). Tests that step the simulator pin the objects where they need them to stay (the grid helper library's fingers
penetrate their objects)."""

import functools
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from supermimic_mlx.dex import kinematics
from supermimic_mlx.dex import networks as dn
from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.dexgo import learner as DL
from supermimic_mlx.dex.dexgo import reward as R
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo import sim as S
from supermimic_mlx.dex.dexgo import task as T
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects
from supermimic_mlx.dex.learner import LearnerCfg
from supermimic_mlx.dex.pen.learner import MACMIMIC_WM
from tests.dexgo_helpers import grid_library
from tests.test_dexgo_task import _mem, _mx, _pack, _rodrigues, _rotated, _scene, _task

OBJ = _test_objects()[:2]
TINY = dict(wm_hidden=(32, 32), critic_hidden=(32, 32), wm_window=4, wm_batch=16, pi_batch=8, critic_minibatches=2,
            critic_epochs=1)  # fmt: skip
WM_KEYS = ["x", "x1", "u", "action", "m", "contact", "terminated", "pulse", "xi"]
NORM_KEYS = ("x", "x1", "u", "m", "action", "contact", "pulse", "xi")
START_KEYS = ["x", "m", "hist", "xi"]


# ------------------------------------------------------------------ helpers
@functools.lru_cache(maxsize=1)
def _lib():
    return grid_library(OBJ)


def _env(n, **kw) -> S.DexGoTaskEnv:
    return S.DexGoTaskEnv(n, OBJ, _lib(), seed=kw.pop("seed", 0), nthread=2, **kw)


def _learner(task, wide: float = 0.0, torque_weight: float = R.W_TORQUE, drop_penalty: float = R.R_DROP,
             **kw) -> DL.DexGoLearner:
    """A tiny learner; wide: its goal_kernel_wide (0: the paper's reward); torque_weight: its torque term's weight;
    drop_penalty: its drop's reward."""
    return DL.DexGoLearner(task, T.XI_DIM, LearnerCfg(**{**TINY, **kw}), seed=0, goal_kernel_wide=wide,
                           torque_weight=torque_weight, drop_penalty=drop_penalty)


def _pinned_records(env, steps: int, scale: float = 0.3, seed: int = 1, taus: list | None = None) -> list[dict]:
    """The objects pinned where they are, then `steps` records of small random actions (no goal is reached before
    step 5, so the memory's goal and the observation follow the recorded steps). taus: gets each step's finger_tau of
    the simulator (the actuator forces of its last physics substep; a world reset during the step shows its reset's)."""
    sc.hold_objects(env.env.batch, env.env.index, np.arange(env.N))
    rng = np.random.default_rng(seed)
    recs = []
    for _ in range(steps):
        recs.append(env.step(rng.uniform(-scale, scale, (env.N, 26)).astype(np.float32))[0])
        if taus is not None:
            taus.append(env.env.state()["finger_tau"])
    return recs


def _start(rec) -> dict:
    """An imagination start of every world from a record (what the trainer's sample_starts gives)."""
    return {k: mx.array(rec[k]) for k in START_KEYS}


def _points(task, mem) -> mx.array:
    return task.points[mx.array(np.asarray(mem["obj"]).astype(np.int32))]


def _np64(a) -> np.ndarray:
    return np.array(a).astype(np.float64)


class _TrueWorld:
    """A world model that returns the recorded transition (state and contacts as saturated logits) and keeps the inputs
    it was given."""

    def __init__(self, x1, contact):
        self.x1, self.logit, self.inputs = mx.array(x1), mx.where(mx.array(contact) > 0.5, 30.0, -30.0), []

    def __call__(self, x, inputs):
        self.inputs.append(inputs)
        return self.x1, self.logit


def _head_state(x) -> np.ndarray:
    """The termination head's state (HEAD_SLICES 0:68) of states x, in NumPy (float64): x[:58], the wrist's velocities
    and gravity in the wrist frame, the wrist's height."""
    x = np.asarray(x, np.float64)
    s = R.unpack(x)
    RWt = np.swapaxes(s["RW"], -1, -2)
    return np.concatenate((x[:, :58], np.einsum("nij,nj->ni", RWt, s["vW"]), np.einsum("nij,nj->ni", RWt, s["wW"]),
                           np.einsum("nij,j->ni", RWt, [0.0, 0.0, -1.0]), s["pW"][:, 2:]), -1)  # fmt: skip


class _Spy:
    """The world model, keeping the inputs it was given."""

    def __init__(self, wm):
        self.wm, self.inputs = wm, []

    def __call__(self, x, inputs):
        self.inputs.append(inputs)
        return self.wm(x, inputs)


def _synthetic_start(task, rng, n) -> dict:
    """n random starts (test_dexgo_task's scenes and memories) with Table S1's masses and gains in xi."""
    s, mem = _scene(rng, n), _mem(rng, n)
    xi = rng.uniform(0, 1, (n, T.XI_DIM))
    xi[:, 0], xi[:, 3], xi[:, 4] = rng.uniform(0.15, 0.3, n), rng.uniform(5.8, 6.2, n), rng.uniform(0.127, 0.156, n)
    x, m = mx.array(_pack(s)), _mx(mem)
    return {"x": x, "m": T.flatten_memory(m), "hist": task.actor_obs(x, m, _points(task, mem)),
            "xi": mx.array(xi.astype(np.float32))}  # fmt: skip


# ------------------------------------------------------------------ tests
def test_shapes():
    """Actor 141 -> 26; world model 168 -> 64 + 26; termination head 68 + 262 = 330 (ruling T7-a); critic 262. The
    world model's inputs tile WM_SLICES: the state's joints and wrist-frame object channels, the wrist's velocities and
    gravity in the wrist frame, xi, the pulse, the raw local geometry and the executed action. The context is
    critic_obs; the head's input on a recorded transition is the invariant state of x1 and its height, then critic_obs
    of x1 under the environment's next memory."""
    assert (DL.OBS_DIM, DL.ACT_DIM, DL.CRITIC_DIM, DL.WM_IN_DIM, DL.HEAD_DIM) == (141, 26, 262, 168, 330)
    for slices, dim in ((DL.WM_SLICES, 168), (DL.HEAD_SLICES, 330)):
        spans = sorted(slices.values())
        assert spans[0][0] == 0 and spans[-1][1] == dim and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert DL.ERROR_FLOOR.shape == (64,) and DL.ERROR_FLOOR.dtype == np.float32
    np.testing.assert_array_equal(DL.ERROR_FLOOR[:52], dn.ERROR_FLOOR)
    np.testing.assert_array_equal(DL.ERROR_FLOOR[52:], np.float32([0.001] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3))

    n = 4
    env = _env(n)
    L = _learner(env.task)
    assert L.actor.norm.mean.shape == (141,) and L.actor.net.layers[-1].weight.shape[0] == 26
    assert L.wm.norm.mean.shape == (168,) and L.wm.net.layers[-1].weight.shape[0] == 64 + 26
    assert L.wm.delta_norm.mean.shape == (64,) and L.wm.error_std().shape == (64,)
    assert L.fail.norm.mean.shape == (330,) and L.critic.norm.mean.shape == (262,)
    recs = _pinned_records(env, 3)
    rec, rec1 = recs[1], recs[2]
    assert not rec["done"].any()
    x, x1, u, a, m, c, pulse, xi = (mx.array(rec[k]) for k in ("x", "x1", "u", "action", "m", "contact", "pulse", "xi"))
    mem = T.unflatten_memory(m)
    pts = _points(env.task, mem)
    inp = L.wm_inputs(x, xi, pulse, u, pts)
    assert inp.shape == (n, 168)
    s = R.unpack(rec["x"].astype(np.float64))
    RWt = np.swapaxes(s["RW"], -1, -2)
    um = R.unpack(x)
    parts = {"q_qd": rec["x"][:, :40], "object": rec["x"][:, 40:58],
             "wrist_vel": np.concatenate((np.einsum("nij,nj->ni", RWt, s["vW"]),
                                          np.einsum("nij,nj->ni", RWt, s["wW"])), -1),
             "gravity": np.einsum("nij,j->ni", RWt, [0.0, 0.0, -1.0]), "xi": rec["xi"], "pulse": rec["pulse"],
             "geo": np.array(env.task.geometry(um["q"], um["pC"], um["RC"], pts)).reshape(n, 60),
             "u": rec["u"]}  # fmt: skip
    assert list(parts) == list(DL.WM_SLICES)
    for name, (lo, hi) in DL.WM_SLICES.items():
        np.testing.assert_allclose(_np64(inp[:, lo:hi]), parts[name], atol=1e-5, err_msg=name)
    assert 0.0 < np.abs(parts["geo"]).max() < 0.3  # metres, not the encoded geometry
    x1p, logit = L.wm(x, inp)
    assert x1p.shape == (n, 76) and logit.shape == (n, 26)
    np.testing.assert_array_equal(np.array(L.context(x, mem, xi, pts)), np.array(env.task.critic_obs(x, mem, xi, pts)))
    head = L.true_features(x1, m, a, u, c, xi)
    assert head.shape == (n, 330)
    np.testing.assert_allclose(_np64(head[:, :68]), _head_state(rec["x1"]), atol=1e-5)
    np.testing.assert_array_equal(np.array(head[:, :67]), np.array(L.wm_inputs(x1, xi, pulse, u, pts)[:, :67]))
    env_next = T.unflatten_memory(mx.array(rec1["m"]))  # the environment's memory after the step
    np.testing.assert_allclose(np.array(head[:, 68:]), np.array(env.task.critic_obs(x1, env_next, xi, pts)), atol=1e-5)
    assert L.act(mx.array(rec["hist"])).shape == (n, 26)


def test_options_rejected():
    """MacMimic's reorient world-model options, imagined goal relabeling, the hard task logic, the pen's 4x velocity
    noise, the cube's observation outliers switched off, a context other than DexGO's 12 values and a negative or
    non-finite wide goal kernel are errors, not silently ignored; noise-free imagination and imag_push=False are
    accepted. The reorient task's step and cube symmetry windows raise."""
    task = _task()
    for flag in MACMIMIC_WM:
        with pytest.raises(ValueError, match=flag):
            _learner(task, **{flag: True})
    for kw, name in ((dict(imag_goal_frac=0.5), "imag_goal_frac"), (dict(soft_task=False), "soft_task"),
                     (dict(imag_vel_noise_4x=True), "imag_vel_noise_4x"),
                     (dict(imag_obs_outliers=False), "imag_obs_outliers")):  # fmt: skip
        with pytest.raises(ValueError, match=name):
            _learner(task, **kw)
    with pytest.raises(ValueError, match="xi_dim"):
        DL.DexGoLearner(task, 46, LearnerCfg(**TINY))
    for bad in (-1.0, math.nan, math.inf):  # the wide goal kernel's width (ruling P3-h): finite, >= 0
        with pytest.raises(ValueError, match="goal_kernel_wide"):
            _learner(task, wide=bad)
    for bad in (-0.01, math.nan, math.inf):  # the torque term's weight (ruling P3-t): finite, >= 0
        with pytest.raises(ValueError, match="torque_weight"):
            _learner(task, torque_weight=bad)
    assert _learner(task).torque_weight == R.W_TORQUE == 0.01 and _learner(task, torque_weight=0.0025).torque_weight == 0.0025
    for bad in (0.01, math.nan, math.inf, -math.inf):  # the drop's reward (ruling P3-u): finite, <= 0
        with pytest.raises(ValueError, match="drop_penalty"):
            _learner(task, drop_penalty=bad)
    assert _learner(task).drop_penalty == R.R_DROP == -30.0 and _learner(task, drop_penalty=-90.0).drop_penalty == -90.0
    _learner(task, imag_obs_noise=False, imag_obs_outliers=False)
    L = _learner(task, imag_push=False)
    with pytest.raises(NotImplementedError):
        L.step_task(*[None] * 9)
    with pytest.raises(ValueError, match="sym"):
        L._wm_loss({"sym": mx.zeros((2, 3, 3))}, None)


def test_wm_inputs_invariant():
    """Review Focus 1. Turning the whole scene about world z (the wrist's pose and velocities, the object's world pose
    and velocities, the world force pulse) and shifting it leaves the world model's inputs unchanged (1e-5); about any
    other axis only the gravity slice changes, to the turned wrist's R^T g. The pulse enters as the record has it, in
    the pre-step wrist frame."""
    task = _task()
    L = _learner(task)
    rng = np.random.default_rng(4)  # test_yaw_invariance's scenes
    n = 16
    s, mem = _scene(rng, n), _mem(rng, n)
    xi = mx.array(rng.uniform(0, 1, (n, T.XI_DIM)).astype(np.float32))
    u = mx.array(rng.uniform(-0.1, 0.1, (n, 26)).astype(np.float32))
    pulse_world = rng.normal(0, 0.5, (n, 3))
    pts = _points(task, mem)

    def inputs(s_, pulse_):
        pulse = np.einsum("nji,nj->ni", s_["RW"], pulse_)  # R_W^T pulse: the replay's frame
        return _np64(L.wm_inputs(mx.array(_pack(s_)), xi, mx.array(pulse.astype(np.float32)), u, pts))

    ref = inputs(s, pulse_world)
    assert np.isfinite(ref).all()
    shift = np.array([0.4, -0.2, 0.3])
    for yaw in (0.3, math.pi / 2, math.pi, -2.0):
        Q = _rodrigues([0, 0, 1], yaw)
        s2, _ = _rotated(s, mem, Q)
        s2 = dict(s2, pW=s2["pW"] + shift, p_obj=s2["p_obj"] + shift)
        np.testing.assert_allclose(inputs(s2, pulse_world @ Q.T), ref, atol=1e-5, err_msg=f"yaw {yaw}")
    g0, g1 = DL.WM_SLICES["gravity"]
    rest = np.r_[0:g0, g1 : DL.WM_IN_DIM]
    for axis, angle in (([1, 0, 0], 0.7), ([0, 1, 0], -1.2), ([1, 1, 1], 2.5), ([0.3, -0.5, 0.2], math.pi)):
        Q = _rodrigues(axis, angle)
        s2, _ = _rotated(s, mem, Q)
        got = inputs(s2, pulse_world @ Q.T)
        np.testing.assert_allclose(got[:, rest], ref[:, rest], atol=1e-5, err_msg=str(axis))
        assert np.abs(got[:, g0:g1] - ref[:, g0:g1]).max() > 0.1
        np.testing.assert_allclose(got[:, g0:g1], np.einsum("nji,j->ni", Q @ s["RW"], [0.0, 0.0, -1.0]), atol=1e-6)


@pytest.mark.parametrize("wide", [0.0, 4.0], ids=["paper", "wide4"])
def test_imagined_step_matches_simulator(wide):
    """One imagined step on recorded transitions (the world model returning the recorded x1 and saturated contact
    logits, the actor the recorded action) from a 16-world replay start: the executed action is the record's u, the
    reward is reward_np on the record with the analytic PD torque at the post-step state x1 with each world's gains
    (no drop), and the next observation is the one the environment's policy saw next (no observation noise on either
    side). The imagined torque cost matches the simulator's (reward_np with its finger_tau, the last physics substep's
    actuator forces) within a mean of 0.015 and a maximum of 0.05 per world-step (ruling I1; measured 0.005 / 0.011
    here, 0.034 / 0.091 with the pre-step state's torque; the cover term is at most 0.075). The world model's inputs
    carry the clean geometry of each step's state. With the termination head on (P_head clipped to 0.1), the head sees
    x1 under the environment's next memory, the step ends with probability 0.1 and its reward pays 0.1 x the drop's
    -30. With the wide goal kernel (ruling P3-h, W = 4 in the environment and the learner) the same holds: the
    simulator's recorded reward is reward_np with W (its finger_tau), imagination's reward_np with W (the analytic
    torque), and W changes the reward of these steps (by more than 0.01)."""
    n = 16
    env = _env(n, obs_noise=False, goal_kernel_wide=wide)
    assert env.goal_kernel_wide == wide
    taus = []
    recs = _pinned_records(env, 4, taus=taus)
    rec, rec1 = recs[2], recs[3]
    keep = ~rec["done"]
    assert keep.sum() >= 12
    L = _learner(env.task, wide=wide, horizon=2, imag_obs_noise=False)
    assert L.goal_kernel_wide == wide
    a = mx.array(rec["action"])
    seen = []
    L.actor = lambda obs: (seen.append(obs), a)[1]
    L.wm = world = _TrueWorld(rec["x1"], rec["contact"])
    _, (_, rs, conts, _, _) = L._rollout(_start(rec), mx.array(0.0), mx.random.key(0))
    np.testing.assert_array_equal(np.array(seen[0]), rec["hist"])
    np.testing.assert_allclose(np.array(world.inputs[0][:, 142:]), rec["u"], atol=1e-6)  # the executed action
    mem = {k: _np64(v) for k, v in T.unflatten_memory(mx.array(rec["m"])).items()}
    x1, u, xi = (rec[k].astype(np.float64) for k in ("x1", "u", "xi"))
    tau = np.clip(xi[:, 3:4] * (u[:, 6:] - x1[:, :20]) - xi[:, 4:5] * x1[:, 20:40], -2.0, 2.0)
    assert (np.abs(tau) < 2.0).any()
    r, terms, _ = R.reward_np(rec["x1"], mem, mem["sigma"], rec["action"], mem["a1"], mem["a2"], rec["contact"], tau,
                              np.zeros(n, bool), wide=wide)  # fmt: skip
    assert np.abs(terms["smooth"]).max() > 0 and np.abs(terms["torque"]).max() > 0
    np.testing.assert_allclose(np.array(rs[0])[keep], r[keep], atol=1e-3)
    r_sim, terms_sim, _ = R.reward_np(rec["x1"], mem, mem["sigma"], rec["action"], mem["a1"], mem["a2"], rec["contact"],
                                      taus[2], np.zeros(n, bool), wide=wide)  # fmt: skip
    np.testing.assert_allclose(rec["reward"][keep], r_sim[keep], rtol=1e-5, atol=1e-6)  # the simulator's own reward
    if wide > 0:
        r_paper = R.reward_np(rec["x1"], mem, mem["sigma"], rec["action"], mem["a1"], mem["a2"], rec["contact"], tau,
                              np.zeros(n, bool))[0]  # fmt: skip
        assert np.abs(r - r_paper)[keep].max() > 0.01
    gap = np.abs(np.array(rs[0], np.float64) - r_sim)[keep]  # the torque terms' gap: every other term is the same
    np.testing.assert_allclose(gap, np.abs(terms["torque"] - terms_sim["torque"])[keep], atol=1e-3)
    assert gap.mean() < 0.015 and gap.max() < 0.05, (gap.mean(), gap.max())
    assert (np.array(conts[0])[keep] > 0.999).all()  # no drop, no head
    np.testing.assert_allclose(np.array(seen[1])[keep], rec1["hist"][keep], atol=1e-4)
    g0, g1 = DL.WM_SLICES["geo"]
    pts = _points(env.task, mem)
    for j, state in enumerate((rec["x"], rec["x1"])):  # step 1 starts from the world model's x1
        um = R.unpack(mx.array(state))
        geo = np.array(env.task.geometry(um["q"], um["pC"], um["RC"], pts)).reshape(n, 60)
        np.testing.assert_allclose(np.array(world.inputs[j][:, g0:g1]), geo, atol=1e-6, err_msg=f"step {j}")
        np.testing.assert_allclose(np.array(world.inputs[j][:, :58]), state[:, :58], atol=1e-6)

    heads = []
    L.fail = lambda f: (heads.append(f), mx.full(f.shape[:-1], 10.0))[1]
    L.use_fail = 1.0
    _, (_, rs, conts, _, _) = L._rollout(_start(rec), mx.array(0.0), mx.random.key(0))
    env_next = T.unflatten_memory(mx.array(rec1["m"]))
    x1, xi1 = mx.array(rec["x1"]), mx.array(rec["xi"])
    np.testing.assert_allclose(_np64(heads[0][:, :68]), _head_state(rec["x1"]), atol=1e-5)
    np.testing.assert_allclose(np.array(heads[0][:, 68:])[keep],
                               np.array(env.task.critic_obs(x1, env_next, xi1, pts))[keep], atol=1e-5)  # fmt: skip
    np.testing.assert_allclose(np.array(conts[0])[keep], 0.9, atol=1e-4)
    np.testing.assert_allclose(np.array(rs[0])[keep], r[keep] + 0.1 * R.R_DROP, atol=1e-3)


def test_imagined_reward_takes_the_torque_weight():
    """Ruling P3-t: the learner's torque_weight is imagination's reward's (default 0.01): on the same recorded step
    (the world model returning the recorded x1 and contact, the actor the recorded action), weights 0.01 and 0.0025
    give imagined rewards differing by exactly 0.75 x the 0.01 torque term (reward_np on the analytic torque), the
    0.0025 reward being the higher."""
    n = 16
    env = _env(n, obs_noise=False)
    rec = _pinned_records(env, 3)[2]
    keep = ~rec["done"]
    rs = {}
    for w in (0.01, 0.0025):
        L = _learner(env.task, horizon=2, imag_obs_noise=False, torque_weight=w)
        a = mx.array(rec["action"])
        L.actor = lambda obs, a=a: a
        L.wm = _TrueWorld(rec["x1"], rec["contact"])
        _, (_, r, _, _, _) = L._rollout(_start(rec), mx.array(0.0), mx.random.key(0))
        rs[w] = np.array(r[0], np.float64)
    mem = {k: _np64(v) for k, v in T.unflatten_memory(mx.array(rec["m"])).items()}
    x1, u, xi = (rec[k].astype(np.float64) for k in ("x1", "u", "xi"))
    tau = np.clip(xi[:, 3:4] * (u[:, 6:] - x1[:, :20]) - xi[:, 4:5] * x1[:, 20:40], -2.0, 2.0)
    t0 = R.reward_np(rec["x1"], mem, mem["sigma"], rec["action"], mem["a1"], mem["a2"], rec["contact"], tau,
                     np.zeros(n, bool))[1]["torque"]  # fmt: skip
    assert np.abs(t0[keep]).max() > 0.01
    np.testing.assert_allclose((rs[0.0025] - rs[0.01])[keep], -0.75 * t0[keep], rtol=0, atol=2e-3)


def test_imagined_reward_takes_the_drop_penalty():
    """Ruling P3-u: the learner's drop_penalty is imagination's reward's (default -30): on the same recorded step (the
    world model returning the recorded x1 and contact, the actor the recorded action, the termination head saturated so
    the drop probability is the failure clip 0.1), penalties -30 (the default) and -90 give imagined rewards differing
    by exactly 0.1 x 60 = 6, every other term alike, the -90 reward being the lower."""
    n = 16
    env = _env(n, obs_noise=False)
    rec = _pinned_records(env, 3)[2]
    keep = ~rec["done"]
    rs = {}
    for pen in (None, -30.0, -90.0):
        L = _learner(env.task, horizon=2, imag_obs_noise=False, **({} if pen is None else {"drop_penalty": pen}))
        a = mx.array(rec["action"])
        L.actor = lambda obs, a=a: a
        L.wm = _TrueWorld(rec["x1"], rec["contact"])
        L.fail = lambda f: mx.full(f.shape[:-1], 10.0)
        L.use_fail = 1.0
        _, (_, r, _, _, _) = L._rollout(_start(rec), mx.array(0.0), mx.random.key(0))
        rs[pen] = np.array(r[0], np.float64)
    np.testing.assert_array_equal(rs[None], rs[-30.0])
    assert keep.any()
    np.testing.assert_allclose((rs[-30.0] - rs[-90.0])[keep], 0.1 * 60.0, rtol=0, atol=2e-3)


def test_imagined_observation_noise():
    """With imag_obs_noise (the default) the imagined observation carries the simulator's finger noise: against the
    noise-free imagined observation of the same step, q moves by U(+-0.02) per joint, the joint error q* - q and the
    PD error cmd - q by minus the same draw, and the goal errors and gravity do not move."""
    n = 8
    env = _env(n)
    rec = _pinned_records(env, 2)[-1]
    seen = {}
    for noise in (True, False):
        L = _learner(env.task, horizon=2, imag_obs_noise=noise)
        obs = []
        L.actor = lambda o, obs=obs: (obs.append(o), mx.array(rec["action"]))[1]
        L.wm = _TrueWorld(rec["x1"], rec["contact"])
        L._rollout(_start(rec), mx.array(0.0), mx.random.key(4))
        seen[noise] = _np64(obs[1])
    dev = seen[True] - seen[False]
    sl = {k: slice(*v) for k, v in T.OBS_SLICES.items()}
    dq = dev[:, sl["q"]]
    assert 0 < np.abs(dq).max() <= 0.02 + 1e-6 and np.abs(dq).min() > 0
    np.testing.assert_allclose(dev[:, sl["eq"]], -dq, atol=1e-5)
    np.testing.assert_allclose(dev[:, sl["pd"]], -dq, atol=1e-5)
    for k in ("eG", "eC", "eH", "gravity"):
        np.testing.assert_array_equal(dev[:, sl[k]], 0.0, err_msg=k)


def test_imagination_keeps_goal():
    """Over a 4-step imagined rollout (the learner's own world model) every step's memory keeps the start's goal fields
    bit for bit (G*, C*, q*, sigma, the task, the object, the anchor); its finger command follows the clipping rule
    from the actor's a_q (clipped at the joint limits), and a1, a2 shift by one action per step."""
    n, H = 8, 4
    env = _env(n)
    rec = _pinned_records(env, 2)[-1]
    lo, hi = np.array(env.task.lo), np.array(env.task.hi)
    near_hi = (np.arange(n) % 2 == 0)[:, None]
    mem0 = T.unflatten_memory(mx.array(rec["m"]))
    mem0["cmd"] = mx.array(np.where(near_hi, hi - 0.01, lo + 0.01).astype(np.float32))  # a full step crosses a limit
    st = dict(_start(rec), m=T.flatten_memory(mem0))
    rng = np.random.default_rng(2)
    acts = rng.uniform(-1, 1, (H, n, 26)).astype(np.float32)
    acts[0, :, 6:] = np.where(near_hi, 1.0, -1.0)  # step 0: towards the near limit
    L = _learner(env.task, horizon=H)
    calls = iter(range(H))
    L.actor = lambda obs: mx.array(acts[next(calls)])
    mems, context = [], L.context
    L.context = lambda x, mem, *args, **kw: (mems.append(mem), context(x, mem, *args, **kw))[1]
    L._rollout(st, mx.array(0.0), mx.random.key(0))
    assert len(mems) == H + 1
    for t in range(H):
        m0, m1 = ({k: np.array(v) for k, v in mm.items()} for mm in (mems[t], mems[t + 1]))
        for k in T.GOAL_FIELDS:
            np.testing.assert_array_equal(m1[k], np.array(mem0[k]), err_msg=f"{k} at step {t}")
        np.testing.assert_allclose(m1["cmd"], np.clip(m0["cmd"] + 0.0417 * acts[t, :, 6:], lo, hi), atol=1e-6)
        np.testing.assert_array_equal(m1["a1"], acts[t])
        np.testing.assert_array_equal(m1["a2"], m0["a1"])
        np.testing.assert_array_equal(m1["age"], m0["age"] + 1)
    cmd1 = np.array(mems[1]["cmd"])
    np.testing.assert_array_equal(cmd1[0::2], np.broadcast_to(hi, (n // 2, 20)))
    np.testing.assert_array_equal(cmd1[1::2], np.broadcast_to(lo, (n // 2, 20)))


def test_imagined_sigma_follows_the_curriculum():
    """Ruling I2: imagination's kernel width is the curriculum's current width of each start's task (the learner's
    `widths`, which the trainer sets from Curriculum.widths), not the width the replay's memory recorded when its goal
    started: every imagined step's memory, the critic's sigma / 10 input and the reward's kernel use it. In the compiled
    policy update `widths` is an input: a change between two updates reaches the second (mx.compile would otherwise
    freeze the first value)."""
    n = 8
    env = _env(n, obs_noise=False)
    rec = _pinned_records(env, 3)[-1]
    mem = {k: _np64(v) for k, v in T.unflatten_memory(mx.array(rec["m"])).items()}
    assert (mem["sigma"] == 10.0).all()  # recorded at the curriculum's first width
    task = mem["task"].argmax(-1)
    L = _learner(env.task, horizon=2, imag_obs_noise=False)
    np.testing.assert_array_equal(np.array(L.widths), np.full(15, 10.0))  # the curriculum's start until set
    widths = np.linspace(0.5, 7.5, 15).astype(np.float32)  # every task's width differs from 10 and from the others'
    L.widths = widths
    a = mx.array(rec["action"])
    L.actor = lambda obs: a
    L.wm = _TrueWorld(rec["x1"], rec["contact"])
    mems, context = [], L.context
    L.context = lambda x, m, *args, **kw: (mems.append(m), context(x, m, *args, **kw))[1]
    _, (ctxs, rs, _, _, _) = L._rollout(_start(rec), mx.array(0.0), mx.random.key(0))
    sig = widths[task]
    for t, m in enumerate(mems):
        np.testing.assert_array_equal(np.array(m["sigma"]), sig, err_msg=f"step {t}")
    s0 = T.CRITIC_SLICES["sigma"][0]
    np.testing.assert_allclose(np.array(ctxs[:, :, s0]), np.broadcast_to(sig / 10, (3, n)), rtol=1e-6)
    keep = ~rec["done"]
    x1, u, xi = (rec[k].astype(np.float64) for k in ("x1", "u", "xi"))
    tau = np.clip(xi[:, 3:4] * (u[:, 6:] - x1[:, :20]) - xi[:, 4:5] * x1[:, 20:40], -2.0, 2.0)
    args = (rec["action"], mem["a1"], mem["a2"], rec["contact"], tau, np.zeros(n, bool))
    r, _, E = R.reward_np(rec["x1"], mem, sig, *args)
    r_old, _, _ = R.reward_np(rec["x1"], mem, mem["sigma"], *args)
    np.testing.assert_allclose(np.array(rs[0])[keep], r[keep], atol=1e-3)
    assert np.abs(r - r_old)[keep].max() > 0.01, E  # the recorded width would pay a different kernel
    # the compiled update: two calls with different widths, each update's critic rows carry its own
    L2 = _learner(env.task, horizon=2, imag_obs_noise=False)
    st = _start(rec)
    for w in (widths, widths[::-1].copy()):
        L2.widths = w
        _, _, feats, _, _ = L2._pi_c(st, mx.array(0.0), mx.array(0.0), mx.random.key(1))
        np.testing.assert_allclose(np.array(feats[:, s0]), np.tile(w[task] / 10, 2), rtol=1e-6)
    with pytest.raises(ValueError, match="widths"):
        L2.widths = np.ones(14)


def test_imagined_drop():
    """A start whose object sits 20 cm off its anchor segment [anchor, C*_p] (the world model keeping it there, in
    contact as recorded): the step-0 termination probability (the soft drop rule, no head) exceeds 0.99, and the reward
    is within 0.5 of the kernel and regularization terms minus 30."""
    n = 8
    env = _env(n)
    rec = _pinned_records(env, 2)[-1]
    mem = T.unflatten_memory(mx.array(rec["m"]))
    anchor, C_p = _np64(mem["anchor"]), _np64(mem["C_p"])
    v = C_p - anchor
    r = np.random.default_rng(3).normal(size=(n, 3))
    perp = r - (r * v).sum(-1, keepdims=True) / np.maximum((v * v).sum(-1, keepdims=True), 1e-12) * v
    perp /= np.linalg.norm(perp, axis=-1, keepdims=True)
    x = rec["x"].copy()
    x[:, 40:43] = anchor + 0.2 * perp  # 20 cm off the segment, beside its anchor end
    np.testing.assert_allclose(R.seg_distance(x[:, 40:43].astype(np.float64), anchor, C_p), 0.2, atol=1e-5)
    L = _learner(env.task, horizon=1)
    a = mx.array(rec["action"])
    L.actor = lambda obs: a
    L.wm = world = _TrueWorld(x, rec["contact"])
    _, (_, rs, conts, _, _) = L._rollout(dict(_start(rec), x=mx.array(x)), mx.array(0.0), mx.random.key(0))
    assert (1 - np.array(conts[0]) > 0.99).all()
    xm, xi = mx.array(x), mx.array(rec["xi"])
    tau = env.task.pd_torque(xm, env.task.finger_command(mem["cmd"], a[:, 6:]), xi[:, 3], xi[:, 4])
    _, terms, _ = R.reward(xm, mem, a, mx.sigmoid(world.logit), tau, mx.zeros((n,)))
    expect = sum(_np64(terms[k]) for k in ("kernel", "cover", "torque", "smooth")) + R.R_DROP
    assert np.abs(_np64(rs[0]) - expect).max() < 0.5, (_np64(rs[0]), expect)


def test_imagined_pulses():
    """Imagined force pulses follow the simulator's distribution (plan Call 7): a quarter of the steps get one,
    N(0, (2 N/kg x mass)^2) per axis (the world model's pulse input); imag_push=False turns them off."""
    task = _task()
    n, H = 64, 8
    st = _synthetic_start(task, np.random.default_rng(8), n)
    mass = np.array(st["xi"][:, 0])
    for push in (True, False):
        L = _learner(task, horizon=H, imag_push=push)
        L.wm = spy = _Spy(L.wm)
        L._rollout(st, mx.array(0.0), mx.random.key(1))
        P = np.stack([np.array(i[:, 79:82]) for i in spy.inputs])  # (H, n, 3)
        if not push:
            assert not P.any()
            continue
        fired = np.abs(P).max(-1) > 0
        assert abs(fired.mean() - 0.25) < 5 * math.sqrt(0.25 * 0.75 / fired.size), fired.mean()
        z = (P / (2.0 * mass)[None, :, None])[fired]
        assert abs(z.std() - 1) < 0.15 and abs(z.mean()) < 0.25, (z.mean(), z.std())


def _replay(env, L, steps=12, also=()):
    """`steps` steps of random actions in a replay (the environment's record), the learner's normalizers (and those of
    the learners `also`) fed as collected (the training worlds, a batch with an invalid row skipped); returns the
    replay, a batch of world-model windows and a batch of imagination starts (as the trainer gives them)."""
    N = env.N
    buf = DexReplay(steps, N, env.replay_fields(), seed=0)
    rows = buf.train_envs
    rng = np.random.default_rng(0)
    for _ in range(steps):
        rec, _ = env.step(rng.uniform(-1, 1, (N, 26)).astype(np.float32))
        buf.add(rec)
        for learner in (L, *also):
            learner.update_norms(*(mx.array(rec[k][rows]) for k in NORM_KEYS), mx.array(bool(rec["valid"][rows].all())))
    w = buf.sample(32, L.cfg.wm_window, keys=WM_KEYS)
    wm = {k: mx.array(v) for k, v in w.items() if k != "env"}
    wm["terminated"] = wm["terminated"].astype(mx.float32)
    s = buf.sample_starts(8, START_KEYS)
    return buf, wm, {k: mx.array(v) for k, v in s.items() if k != "env"}


class _ReplayWorld:
    """A world model that predicts a window's recorded steps (each step's x1 and its contacts as saturated logits)."""

    def __init__(self, w):
        self.w, self.inputs = w, []

    def __call__(self, x, inputs):
        j = len(self.inputs)
        self.inputs.append(inputs)
        return self.w["x1"][:, j], mx.where(self.w["contact"][:, j] > 0.5, 30.0, -30.0)

    def error_std(self):
        return mx.array(DL.ERROR_FLOOR)


def test_window_recursion():
    """World-model windows: each step's input carries the window's xi (its first step's), the step's recorded pulse and
    executed action, the chained state (x <- the predicted x1) and its clean geometry. A world model that predicts the
    recorded steps has no state loss, and its termination-head features (the memory restarted from each step's record,
    advanced by the predicted contacts) are the true ones. Ruling T7-b: the true branch is the recorded x1 under the
    environment's next memory (true_features) whatever LearnerCfg.head_true_memory says (its shared default is
    "recorded"), not under the step's recorded memory."""
    env = _env(16)
    for cfg_value in ("recorded", "next"):
        L = _learner(env.task, head_true_memory=cfg_value)
        assert L.cfg.head_true_memory == "next"
        _, wm, _ = _replay(env, L, steps=8)
        L.wm = world = _ReplayWorld(wm)
        loss, (pred, true) = L._wm_loss(wm, None)
        assert pred.shape == true.shape == (32, 4, 330)
        assert float(loss) < 1e-6
        pts = _points(env.task, T.unflatten_memory(wm["m"][:, 0]))
        sl = DL.WM_SLICES
        stale = 0.0
        for j in range(L.cfg.wm_window):
            inp = np.array(world.inputs[j])
            x = wm["x"][:, 0] if j == 0 else wm["x1"][:, j - 1]
            um = R.unpack(x)
            geo = np.array(env.task.geometry(um["q"], um["pC"], um["RC"], pts)).reshape(32, 60)
            np.testing.assert_allclose(inp[:, slice(*sl["q_qd"])], np.array(x[:, :40]), atol=1e-6)
            np.testing.assert_allclose(inp[:, slice(*sl["geo"])], geo, atol=1e-6)
            np.testing.assert_array_equal(inp[:, slice(*sl["xi"])], np.array(wm["xi"][:, 0]))
            np.testing.assert_array_equal(inp[:, slice(*sl["pulse"])], np.array(wm["pulse"][:, j]))
            np.testing.assert_array_equal(inp[:, slice(*sl["u"])], np.array(wm["u"][:, j]))
            np.testing.assert_allclose(np.array(pred[:, j]), np.array(true[:, j]), atol=1e-5, err_msg=f"step {j}")
            x1r, m = wm["x1"][:, j], wm["m"][:, j]
            want = L.true_features(x1r, m, wm["action"][:, j], wm["u"][:, j], wm["contact"][:, j], wm["xi"][:, 0])
            live = np.array(wm["mask"][:, j]) > 0  # a step after a reset (masked) keeps the window's first object
            np.testing.assert_allclose(np.array(true[:, j])[live], np.array(want)[live], atol=1e-6)
            recorded = env.task.critic_obs(x1r, T.unflatten_memory(m), wm["xi"][:, 0], pts)
            stale = max(stale, float(np.abs(np.array(true[:, j, 68:] - recorded)[live]).max()))
        assert stale > 1e-3  # the recorded (pre-step) memory would differ (a1, a2, the command, the age)


def test_non_finite_records():
    """Windows whose masked steps hold non-finite records (a broken world's x1 after its episode ended; a window that
    starts at an invalid record) give the same finite loss and the same world-model and head update as with finite
    records there: masked steps contribute exactly 0. A non-finite record on a counted step makes the gradients
    non-finite: the world model's and the head's optimizer steps are skipped, networks and optimizer states unchanged."""
    env = _env(16)
    L1, L2 = _learner(env.task), _learner(env.task)
    _, wm, _ = _replay(env, L1, steps=8, also=(L2,))
    mask = np.array(wm["mask"])
    mask[0, 2:] = 0.0  # window 0: its episode ends at its second step
    mask[1, :] = 0.0  # window 1: its first record is invalid
    clean = dict(wm, mask=mx.array(mask))
    x, x1 = np.array(wm["x"]), np.array(wm["x1"])
    x1[0, 2:] = np.nan
    x[1, 0], x1[1] = np.nan, np.inf
    broken = dict(clean, x=mx.array(x), x1=mx.array(x1))
    loss_clean, loss_broken = float(L1._wm_loss(clean, None)[0]), float(L1._wm_loss(broken, None)[0])
    assert np.isfinite(loss_broken) and loss_broken == pytest.approx(loss_clean, rel=1e-6)
    before = {k: np.array(v) for k, v in tree_flatten(L1.state)}
    out = (*L1.wm_update(clean, 1e-3), *L2.wm_update(broken, 1e-3))
    mx.eval(out, L1.state, L2.state)
    assert all(np.isfinite(float(v)) for v in out), out
    s1, s2 = ({k: np.array(v) for k, v in tree_flatten(L.state)} for L in (L1, L2))
    for k in s1:
        assert np.isfinite(s2[k]).all(), k
        np.testing.assert_allclose(s2[k], s1[k], rtol=0, atol=1e-7, err_msg=k)
    for part in ("1.net", "2.net"):  # the world model and the head took their step
        assert any(not np.array_equal(before[k], s2[k]) for k in before if k.startswith(part)), part

    x1 = np.array(wm["x1"])
    x1[int(np.flatnonzero(mask[:, 0] > 0)[0]), 0] = np.nan  # a counted step
    loss, head_loss = L2.wm_update(dict(clean, x1=mx.array(x1)), 1e-3)
    mx.eval(loss, head_loss, L2.state)
    assert not np.isfinite(float(loss)) and not np.isfinite(float(head_loss))
    after = {k: np.array(v) for k, v in tree_flatten(L2.state)}
    for k in s2:
        if k.split(".")[0] in ("1", "2", "5", "6"):  # world model, head, their optimizers
            np.testing.assert_array_equal(after[k], s2[k], err_msg=k)
        assert np.isfinite(after[k]).all(), k


def test_head_input_invariant():
    """Ruling T7-a. Turning the whole scene about world z (the wrist's pose and velocities, the object's world pose and
    velocities, G*) and shifting it horizontally leaves the termination head's input unchanged (1e-5); a vertical
    shift changes only the wrist's height; a turn about any other axis also changes gravity."""
    task = _task()
    L = _learner(task)
    rng = np.random.default_rng(4)  # test_yaw_invariance's scenes
    n = 16
    s, mem = _scene(rng, n), _mem(rng, n)
    xi = mx.array(rng.uniform(0, 1, (n, T.XI_DIM)).astype(np.float32))
    a = mx.array(rng.uniform(-1, 1, (n, 26)).astype(np.float32))
    u = task.executed(a, mx.array(mem["cmd"].astype(np.float32)))
    contact = mx.array((rng.random((n, 26)) < 0.3).astype(np.float32))

    def head(s_, mem_):
        return _np64(L.true_features(mx.array(_pack(s_)), T.flatten_memory(_mx(mem_)), a, u, contact, xi))

    def moved(Q, shift):
        s2, mem2 = _rotated(s, mem, Q)
        return dict(s2, pW=s2["pW"] + shift, p_obj=s2["p_obj"] + shift), dict(mem2, G_p=mem2["G_p"] + shift)

    ref = head(s, mem)
    assert ref.shape == (n, 330) and np.isfinite(ref).all()
    np.testing.assert_allclose(ref[:, 67], s["pW"][:, 2], atol=1e-6)
    for yaw in (0.3, math.pi / 2, math.pi, -2.0):
        got = head(*moved(_rodrigues([0, 0, 1], yaw), np.array([0.4, -0.2, 0.0])))
        np.testing.assert_allclose(got, ref, atol=1e-5, err_msg=f"yaw {yaw}")
    got = head(*moved(np.eye(3), np.array([0.0, 0.0, 0.25])))
    h = DL.HEAD_SLICES["height"][0]
    np.testing.assert_allclose(got[:, h], ref[:, h] + 0.25, atol=1e-6)
    np.testing.assert_allclose(np.delete(got, h, 1), np.delete(ref, h, 1), atol=1e-5)
    g0, g1 = DL.HEAD_SLICES["gravity"]
    got = head(*moved(_rodrigues([1, 1, 1], 2.5), np.zeros(3)))
    assert np.abs(got[:, g0:g1] - ref[:, g0:g1]).max() > 0.1


def test_one_update_is_finite():
    """64 worlds with randomization (pulses) and 12 steps of random actions in a DexReplay, the normalizers fed as
    collected: with the analytic kinematics gradient and the termination head on, a world-model + head update and a
    policy + critic update give finite losses and finite, nonzero gradients, and change the actor, the world model,
    the head and the critic."""
    was = kinematics.analytic_vjp()
    kinematics.set_analytic_vjp(True)
    try:
        env = _env(64)
        L = _learner(env.task, horizon=4)
        buf, wm, st = _replay(env, L)
        assert np.abs(buf.data["pulse"]).max() > 0 and float(L.wm.norm.count) > 0 and float(L.fail.norm.count) > 0
        L.use_fail = 1.0
        (lw, _), gw = nn.value_and_grad(L.wm, L._wm_loss)(wm, None)
        (lp, _), gp = nn.value_and_grad(L.actor, L._rollout)(st, mx.array(0.0), mx.random.key(0))
        for loss, g in ((lw, gw), (lp, gp)):
            g = [np.array(v) for _, v in tree_flatten(g)]
            assert np.isfinite(float(loss)) and all(np.isfinite(v).all() for v in g)
            assert sum(float((v * v).sum()) for v in g) > 0
        before = {k: np.array(v) for k, v in tree_flatten(L.state)}
        *out, diag = (*L.wm_update(wm, 1e-3), *L.policy_update(st, 1e-3, 0.0, np.random.default_rng(0)))
        mx.eval(out, diag, L.state)
        assert set(diag) == set(DL.PI_DIAGNOSTICS)  # and the policy update's diagnostics (ruling P3-i)
        assert all(np.isfinite(float(v)) for v in [*out, *diag.values()]), (out, diag)
        after = {k: np.array(v) for k, v in tree_flatten(L.state)}
        assert all(np.isfinite(v).all() for v in after.values())
        for part in ("0.net", "1.net", "2.net", "3.net"):  # actor, world model, termination head, critic
            assert any(not np.array_equal(before[k], after[k]) for k in before if k.startswith(part)), part
    finally:
        kinematics.set_analytic_vjp(was)


def _returns(rs, conts, values, gamma: float, lam: float) -> np.ndarray:
    """(B,): the actor's objective in NumPy (float64): G_t = r_t + gamma c_t ((1 - lam) V_{t+1} + lam G_{t+1}), G_H =
    V_H, from rewards and continuations (H, B) and values (H, B) of the states s_1 .. s_H (lam = 1: the horizon's
    discounted, survival-weighted return plus gamma^H S_H V_H)."""
    G = values[-1]
    for t in reversed(range(len(rs))):
        G = rs[t] + gamma * conts[t] * ((1 - lam) * values[t] + lam * G)
    return G


@pytest.mark.parametrize("pi_lam", [1.0, 0.8], ids=["return", "lambda"])
def test_objective_decomposition(pi_lam, monkeypatch):
    """Ruling P3-i: the compiled policy update also returns PI_DIAGNOSTICS from the forward pass it makes. With the
    termination head on (64 worlds, 12 steps of random actions, 8 starts, horizon 4), for the return objective and the
    lambda-return (linear in rewards and values, so its bootstrap is the return of zero rewards):
    - the parts (goal kernel, cover, other regularizers, drop; the critic's bootstrap) sum to minus the actor's loss
      within 1e-5 x (1 + the largest part) (float32 rounding of the sums; measured < 1e-7 x the largest part);
    - each reward part is the mean over the starts of its terms' sum (reward.reward's, captured) weighted by the
      objective's step weights (gamma lam)^t S_t, S_t the survival before step t; the bootstrap is the critic's part
      of the objective; the compiled values match an uncompiled rollout with the same key (rtol 1e-4);
    - pi_gradnorm is the global norm of the actor's gradient before clipping (the uncompiled gradient's, rtol 1e-4);
    - v_start is the critic's mean value at the starts (its normalizer after this batch, as after the update);
    - imag_pfail is the mean capped head probability along the rollout, in (0, failure_clip].
    Every reward term belongs to exactly one part."""
    names = [n for ns in DL.OBJECTIVE_PARTS.values() for n in ns]
    assert sorted(names) == sorted(R.REWARD_TERMS)
    assert DL.PI_DIAGNOSTICS == ("pi_gradnorm", "imag_kernel", "imag_cover", "imag_reg", "imag_drop", "imag_boot",
                                 "imag_pfail", "v_start")  # fmt: skip
    env = _env(64)
    L = _learner(env.task, horizon=4, pi_lam=pi_lam)
    _, _, st = _replay(env, L)
    L.use_fail = 1.0
    c, key, B = L.cfg, mx.random.key(3), 8
    lam = min(pi_lam, 1.0)
    # uncompiled, with each step's reward terms captured, before the update moves the critic's normalizer
    terms, reward = [], R.reward
    monkeypatch.setattr(R, "reward", lambda *a, **kw: (out := reward(*a, **kw), terms.append(out[1]))[0])
    (loss_u, (ctxs, rs, conts, _, diag_u)), g = nn.value_and_grad(L.actor, L._rollout)(st, mx.array(0.0), key)
    values = L.critic(ctxs[1:])  # V(s_1) .. V(s_H), the critic as the rollout saw it
    mx.eval(loss_u, ctxs, rs, conts, diag_u, g, values, terms)
    monkeypatch.undo()
    assert len(terms) == c.horizon and set(diag_u) == set(DL.PI_DIAGNOSTICS) - {"pi_gradnorm", "v_start"}
    rs, conts, values = _np64(rs), _np64(conts), _np64(values)
    S = np.concatenate((np.ones((1, B)), np.cumprod(conts, 0)[:-1]))  # the survival before each step
    weight = (c.gamma * lam) ** np.arange(c.horizon)[:, None] * S
    for k, ns in DL.OBJECTIVE_PARTS.items():
        got = float(diag_u[f"imag_{k}"])
        want = float((weight * np.stack([sum(_np64(tm[n]) for n in ns) for tm in terms])).sum(0).mean())
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6, err_msg=k)
    assert float(diag_u["imag_drop"]) < 0 and float(diag_u["imag_cover"]) > 0 and float(diag_u["imag_reg"]) < 0
    assert float(diag_u["imag_kernel"]) > 0
    np.testing.assert_allclose(-float(loss_u), _returns(rs, conts, values, c.gamma, lam).mean(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(diag_u["imag_boot"]), _returns(0 * rs, conts, values, c.gamma, lam).mean(),
                               rtol=1e-5, atol=1e-6)  # fmt: skip
    assert 0 < float(diag_u["imag_pfail"]) <= c.failure_clip + 1e-7
    gn = math.sqrt(sum(float((v * v).sum()) for _, v in tree_flatten(g)))
    # the compiled update (lr 0: the actor stays; the critic's normalizer takes the batch)
    loss, _, feats, _, diag = L._pi_c(st, mx.array(0.0), mx.array(0.0), key)
    mx.eval(loss, feats, diag)
    assert set(diag) == set(DL.PI_DIAGNOSTICS)
    parts = [float(diag[k]) for k in DL.PI_DIAGNOSTICS if k.startswith("imag_") and k != "imag_pfail"]
    assert len(parts) == 5
    assert abs(sum(parts) + float(loss)) <= 1e-5 * (1 + max(map(abs, parts))), (sum(parts), float(loss))
    for k, v in diag_u.items():
        np.testing.assert_allclose(float(diag[k]), float(v), rtol=1e-4, atol=1e-6, err_msg=k)
    np.testing.assert_allclose(float(loss), float(loss_u), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(float(diag["pi_gradnorm"]), gn, rtol=1e-4)
    np.testing.assert_allclose(float(diag["v_start"]), float(L.critic(feats[:B]).mean()), rtol=1e-6, atol=1e-7)
