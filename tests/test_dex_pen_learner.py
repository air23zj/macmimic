"""The pen-spin learner (supermimic_mlx.dex.pen.learner.PenLearner): its network sizes, imagination's reference (exact
lookup from the memory's clip time, as the environment's), its reward on true transitions (the task's, with the
executed target the environment computed), the clip end as a terminal without bootstrap, the emulated action freeze
(the simulator's rule), one finite world-model and policy update on a short replay, the termination head's charge from
the recorded actuator forces, the 4x imagined velocity noise, and the reorient options it rejects."""

import dataclasses

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from supermimic_mlx.dex.learner import LearnerCfg
from supermimic_mlx.dex.pen.clips import PEN_DIR

pytestmark = pytest.mark.skipif(
    not (PEN_DIR / "clips" / "03_continuous_multi_axis" / "index.json").exists(),
    reason="the pen-spin clips are missing: run tools/download_dex_assets.sh first",
)

TINY = dict(wm_hidden=(32, 32), critic_hidden=(32, 32), wm_window=4, wm_batch=16, pi_batch=8, critic_minibatches=2,
            critic_epochs=1)  # fmt: skip


def _env(n, **kw):
    from supermimic_mlx.dex.pen.sim import PenEnv

    return PenEnv(n, nthread=2, **kw)


def _learner(env, **kw):
    from supermimic_mlx.dex.pen.learner import PenLearner

    return PenLearner(env.task, env.xi.shape[1], LearnerCfg(**{**TINY, **kw}), seed=0, ref=env.ref)


def _start(env, rec, keys=("x", "m", "hist", "wrench")) -> dict:
    """Imagination starts from a replay record of every world (what the trainer's sample_starts gives)."""
    w = {k: mx.array(rec[k]) for k in keys}
    w["xi"] = mx.array(env.xi)
    return w


class _TrueWorld:
    """A world model that returns the recorded transition (state and collision labels as saturated logits) and keeps
    the inputs it was given."""

    def __init__(self, x1, contact):
        self.x1, self.logit, self.inputs = mx.array(x1), mx.where(mx.array(contact) > 0.5, 30.0, -30.0), []

    def __call__(self, x, inputs):
        self.inputs.append(inputs)
        return self.x1, self.logit


def test_shapes():
    """Actor 155 -> 20; world model x 58 + context 46 + wrench 174 + executed target 20 = 298 in, 52 + 15 out;
    critic 301 (the task's critic observation); termination head 58 + 301 + 20 (charge) + 1 (time x dt) + 46 = 426.
    The MacMimic world-model features (cube geometry) are rejected."""
    from supermimic_mlx.dex.pen.learner import MACMIMIC_WM, PenLearner
    from supermimic_mlx.dex.pen.task import unflatten_memory

    env = _env(2, mode="final")
    L = _learner(env)
    assert L.actor.norm.mean.shape == (155,) and L.actor.net.layers[-1].weight.shape[0] == 20
    assert L.wm.norm.mean.shape == (298,) and L.wm.net.layers[-1].weight.shape[0] == 52 + 15
    assert L.critic.norm.mean.shape == (301,) and L.fail.norm.mean.shape == (426,)
    rng = np.random.default_rng(0)
    for _ in range(3):
        rec, _ = env.step(mx.array(rng.uniform(-0.5, 0.5, (2, 20)).astype(np.float32)))
    x, xi, wrench, u = mx.array(rec["x"]), mx.array(env.xi), mx.array(rec["wrench"]), mx.array(rec["u"])
    inp = L.wm_inputs(x, xi, wrench, u)
    assert inp.shape == (2, 298)
    for part, (a, b) in ((x, (0, 58)), (xi, (58, 104)), (wrench, (104, 278)), (u, (278, 298))):
        np.testing.assert_array_equal(np.array(inp[:, a:b]), np.array(part))
    pred, logit = L.wm(x, inp)
    assert pred.shape == (2, 58) and logit.shape == (2, 15)
    mem = unflatten_memory(mx.array(rec["m"]))
    ref = env.ref.lookup(mem["time"], mem["start"], mem["length"])
    ctx = L.context(x, mem, xi)
    assert ctx.shape == (2, 368)
    np.testing.assert_allclose(np.array(ctx[:, :301]), np.array(env.task.critic_obs(x, ref, mem)), atol=1e-6)
    np.testing.assert_array_equal(np.array(ctx[:, 301:321]), np.array(mem["charge"]))
    np.testing.assert_allclose(np.array(ctx[:, 321]), np.array(mem["time"]) * 0.02, rtol=1e-6)
    np.testing.assert_array_equal(np.array(ctx[:, 322:]), env.xi)
    x1, m, a, c, tau = (mx.array(rec[k]) for k in ("x1", "m", "action", "c", "tau"))
    head = L.true_features(x1, m, a, u, c, tau, xi)
    assert head.shape == (2, 426)
    assert L.act(mx.array(rec["hist"])).shape == (2, 20)
    wm_flags = {f.name for f in dataclasses.fields(LearnerCfg) if f.name.startswith("wm_") and f.type == "bool"}
    assert set(MACMIMIC_WM) == wm_flags  # every MacMimic world-model switch of the base class
    for flag in MACMIMIC_WM:
        with pytest.raises(ValueError, match=flag):
            PenLearner(env.task, 46, LearnerCfg(**{**TINY, flag: True}), ref=env.ref)


def test_imagined_reference_matches_env():
    """From the same start (a world holding its clip's first frame for 4 steps, two playing), imagination's reference
    at each step (the command of its critic observation, from the memory's clip time) is the one the environment's
    observation shows at that step; and its lookup on each recorded memory gives the frame the step was rewarded on."""
    from supermimic_mlx.dex.pen.events import Starts
    from supermimic_mlx.dex.pen.task import unflatten_memory

    env = _env(3, mode="trained")
    H = 8
    L = _learner(env, horizon=H)
    k = int(np.argmax(env.store.clip_len))
    env.reset_all(Starts(np.array([k, k, 0]), np.array([0, 10, 3]), np.array([4, 0, 0])))
    assert np.array(env.mem["time"]).tolist() == [-3, 11, 4]  # the reset's command update: time = t0 - hold + 1
    recs = []
    for _ in range(H):
        rec, _ = env.step(mx.zeros((3, 20)))
        recs.append(rec)
    assert not any(r["done"].any() for r in recs)
    for r in recs:
        mem = unflatten_memory(mx.array(r["m"]))
        np.testing.assert_array_equal(np.array(L.reference(mem)["frame"]), r["ref"])
    assert recs[0]["ref"][0] == recs[3]["ref"][0] == env.store.clip_start[k]  # held
    _, (ctxs, _, _, _) = L._rollout(_start(env, recs[0]), mx.array(0.0), mx.random.key(0))
    for t in range(H):
        np.testing.assert_allclose(np.array(ctxs[t][:, :89]), recs[t]["hist"][:, :89], atol=1e-6)


def test_imagined_reward_equals_task():
    """One imagined step on a recorded transition (the world model returning the recorded state and collisions, the
    actor the recorded action): the controller reproduces the environment's executed target (the world model's input),
    the reward is PenTask.reward on x1 with the step's reference, the pre-step memory, the PD torque under each world's
    gains and force limits, and the continuation is 1 - the soft termination."""
    from supermimic_mlx.dex.pen.task import unflatten_memory

    env = _env(4, mode="trained", seed=3)
    L = _learner(env, horizon=1)
    rng = np.random.default_rng(1)
    for _ in range(4):
        rec, _ = env.step(mx.array(rng.uniform(-1, 1, (4, 20)).astype(np.float32)))
    assert not rec["done"].any()
    a = mx.array(rec["action"])
    L.actor = lambda obs: a
    L.wm = world = _TrueWorld(rec["x1"], rec["contact"])
    _, (_, rs, conts, _) = L._rollout(_start(env, rec), mx.array(0.0), mx.random.key(0))
    inp = np.array(world.inputs[0])
    np.testing.assert_allclose(inp[:, -20:], rec["u"], atol=1e-6)  # the executed target
    np.testing.assert_array_equal(inp[:, 104:278], rec["wrench"])
    f = mx.array(rec["ref"])
    ref1 = {k: getattr(env.ref, k)[f] for k in ("q", "p", "R", "links")}
    task, x, u = env.task, rec["x"], rec["u"]
    kp, kd = env.xi[:, 6:26], env.xi[:, 26:46]
    raw = np.array(task.kp) * kp * (u - x[:, :20]) - np.array(task.kd) * kd * x[:, 20:40]
    tau = np.clip(raw, -env.limits, env.limits)
    saturated = np.abs(raw) > env.limits  # where the world's own limits (not the nominal ones) decide the torque
    assert (saturated & (np.abs(env.limits - np.array(task.nominal_limits)) > 1e-3)).any()
    mem0 = unflatten_memory(mx.array(rec["m"]))
    x1 = mx.array(rec["x1"])
    r, _ = task.reward(x1, x1, ref1, mem0, a, mx.array(tau), mx.sigmoid(world.logit), mx.array(env.limits))
    np.testing.assert_allclose(np.array(rs[0]), np.array(r), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(np.array(conts[0]), 1 - np.array(task.soft_terminated(x1, ref1)), atol=1e-6)


def test_clip_end_stops_bootstrap():
    """A start 5 frames before its clip's end: the step that tracks the last frame (the 5th) ends the imagined episode
    (continuation 0, with or without the termination head) and so does every step after it; no value is bootstrapped
    past it. A world mid-clip continues."""
    from supermimic_mlx.dex.pen.events import Starts
    from supermimic_mlx.dex.pen.task import unflatten_memory

    env = _env(2, mode="trained")
    L = _learner(env, horizon=8)
    k = int(np.argmax(env.store.clip_len))
    n = int(env.store.clip_len[k])
    env.reset_all(Starts(np.array([k, k]), np.array([n - 6, 0]), np.array([0, 0])))
    rec, _ = env.step(mx.zeros((2, 20)))
    assert float(unflatten_memory(mx.array(rec["m"]))["time"][0]) == n - 5 and not rec["done"].any()
    for use_fail in (0.0, 1.0):
        L.use_fail = use_fail
        _, (_, _, conts, _) = L._rollout(_start(env, rec), mx.array(0.0), mx.random.key(0))
        c = np.array(conts)
        assert (c[:4, 0] > 0.5).all() and (c[4:, 0] == 0.0).all(), c[:, 0]
        assert (c[:, 1] > 0.5).all(), c[:, 1]


def test_emulated_freeze_follows_the_simulator_rule():
    """Imagination's action freeze is events.freeze_step's rule: a running freeze counts down at the step's start and
    ends at 0 without restarting that step; a free world starts one with probability 0.06 x level on 3 joints for
    U{1 .. max(round(1 + 4 level), 1)} steps (Python's half-to-even rounding); nothing applies on a world's first step."""
    from supermimic_mlx.dex.pen.events import freeze_max_steps, freeze_step
    from supermimic_mlx.dex.pen.learner import emulate_freeze
    from supermimic_mlx.dex.pen.task import PenCfg

    always = dataclasses.replace(PenCfg(), freeze_prob=1.0)
    frozen = np.zeros((4, 20), bool)
    frozen[1, :3] = frozen[2, 4:7] = True
    left, age = np.array([0, 1, 3, 0]), np.array([0, 5, 5, 5])
    mem = dict(frozen=mx.array(frozen.astype(np.float32)), freeze_left=mx.array(left.astype(np.float32)),
               age=mx.array(age.astype(np.float32)))  # fmt: skip
    f, rest, applied = (np.array(v) for v in emulate_freeze(mem, mx.array(1.0), mx.random.key(0), always))
    ref = freeze_step(frozen, left, age, 1.0, np.random.default_rng(0), always)
    for i in (1, 2):  # deterministic: an ending freeze (no restart) and a running one
        np.testing.assert_array_equal(f[i] > 0.5, ref.frozen[i])
        assert rest[i] == ref.freeze_left[i]
        np.testing.assert_array_equal(applied[i], ref.applied[i])
    assert (f[[0, 3]] > 0.5).sum(-1).tolist() == [3, 3] and set(rest[[0, 3]].tolist()) <= {1, 2, 3, 4, 5}
    assert not applied[0].any() and (applied[3] == (f[3] > 0.5)).all()
    n = 40000
    free = dict(frozen=mx.zeros((n, 20)), freeze_left=mx.zeros((n,)), age=mx.ones((n,)))
    for level in (0.0, 0.125, 0.375, 0.5, 1.0):
        f, rest, _ = (np.array(v) for v in emulate_freeze(free, mx.array(level), mx.random.key(1), PenCfg()))
        fired = rest > 0
        p = 0.06 * level
        assert abs(fired.mean() - p) < 5 * np.sqrt(p * (1 - p) / n) + 1e-9, (level, fired.mean())
        if level > 0:
            hi = freeze_max_steps(level)
            assert set(np.unique(rest[fired]).tolist()) == set(range(1, hi + 1)), (level, np.unique(rest[fired]))
            assert ((f[fired] > 0.5).sum(-1) == 3).all() and not (f[~fired] > 0.5).any()


def _replay(env, L, T=12):
    """T steps of random actions in a replay (the environment's record), the learner's normalizers fed as collected;
    returns the replay, a batch of world-model windows and a batch of imagination starts (as the trainer gives them)."""
    from supermimic_mlx.dex.buffer import DexReplay

    N = env.N
    buf = DexReplay(T, N, env.replay_fields(), seed=0)
    rng = np.random.default_rng(0)
    keys = ("x", "x1", "u", "m", "action", "c", "wrench", "tau")  # PenLearner.update_norms
    for _ in range(T):
        rec, _ = env.step(mx.array(rng.uniform(-1, 1, (N, 20)).astype(np.float32)))
        buf.add(rec)
        L.update_norms(*(mx.array(rec[k]) for k in keys), mx.array(env.xi))
    w = buf.sample(32, L.cfg.wm_window)
    wm = {k: mx.array(v) for k, v in w.items() if k != "env"}
    wm["xi"], wm["terminated"] = mx.array(env.xi[w["env"]]), wm["terminated"].astype(mx.float32)
    s = buf.sample_starts(8, ["x", "m", "hist", "wrench"])
    st = {k: mx.array(v) for k, v in s.items() if k != "env"}
    st["xi"] = mx.array(env.xi[s["env"]])
    return buf, wm, st


class _Spy:
    """The world model, keeping the inputs it was given."""

    def __init__(self, wm):
        self.wm, self.inputs = wm, []

    def __call__(self, x, inputs):
        self.inputs.append(inputs)
        return self.wm(x, inputs)

    def error_std(self):
        return self.wm.error_std()


def test_wrench_inputs():
    """World-model windows give each step the wrench the replay recorded for that step (with its executed target);
    imagination holds the start's wrench over the horizon. The window's memory recursion advances the clip time as the
    environment does (the predicted states' head features carry the recorded next memory's time)."""
    from supermimic_mlx.dex.pen.task import unflatten_memory

    env = _env(8, mode="final", seed=2)
    L = _learner(env, horizon=4)
    _, wm, st = _replay(env, L)
    W = np.array(wm["wrench"])
    assert (W[:, 1:] != W[:, :1]).any()  # the wrench changes inside some windows
    L.wm = spy = _Spy(L.wm)
    _, (pred, _) = L._wm_loss(wm, None)
    for j in range(L.cfg.wm_window):
        np.testing.assert_array_equal(np.array(spy.inputs[j][:, 104:278]), W[:, j])
        np.testing.assert_array_equal(np.array(spy.inputs[j][:, 278:]), np.array(wm["u"][:, j]))
    mask = np.array(wm["mask"])
    for j in range(L.cfg.wm_window - 1):
        live = mask[:, j + 1] > 0
        t_next = np.array(unflatten_memory(wm["m"][:, j + 1])["time"])
        np.testing.assert_allclose(np.array(pred[:, j, 58 + 301 + 20])[live], t_next[live] * 0.02, rtol=1e-6)
    spy.inputs.clear()
    L._rollout(st, mx.array(0.0), mx.random.key(0))
    assert len(spy.inputs) == 4 and np.abs(np.array(st["wrench"])).max() > 0
    for inp in spy.inputs:
        np.testing.assert_array_equal(np.array(inp[:, 104:278]), np.array(st["wrench"]))


def test_one_update_is_finite():
    """At curriculum 1 (freezes, pulses and bumps in the replay), with Dex-Supermimic's 4x imagined velocity noise: a
    world-model + termination-head update and a policy + critic update on a short replay give finite losses and
    finite, nonzero gradients, and change the networks."""
    env = _env(8, mode="final", seed=2)
    L = _learner(env, horizon=4, imag_vel_noise_4x=True)
    assert L.obs_task.cfg.joint_vel_noise == 0.2 and env.task.cfg.joint_vel_noise == 0.05
    buf, wm, st = _replay(env, L)
    assert np.abs(buf.data["wrench"]).max() > 0 and buf.data["m"][..., 80:100].any()  # wrenches and freezes
    L.level, L.use_fail = env.level, 1.0
    (lw, _), gw = nn.value_and_grad(L.wm, L._wm_loss)(wm, None)
    (lp, _), gp = nn.value_and_grad(L.actor, L._rollout)(st, mx.array(0.0), mx.random.key(0))
    for loss, g in ((lw, gw), (lp, gp)):
        g = [np.array(v) for _, v in tree_flatten(g)]
        assert np.isfinite(float(loss)) and all(np.isfinite(v).all() for v in g)
        assert sum(float((v * v).sum()) for v in g) > 0
    before = {k: np.array(v) for k, v in tree_flatten(L.state)}
    out = (*L.wm_update(wm, 1e-3), *L.policy_update(st, 1e-3, 0.0, np.random.default_rng(0)))
    mx.eval(out, L.state)
    assert all(np.isfinite(float(v)) for v in out), out
    after = {k: np.array(v) for k, v in tree_flatten(L.state)}
    assert all(np.isfinite(v).all() for v in after.values())
    for part in ("0.net", "1.net", "2.net", "3.net"):  # actor, world model, termination head, critic
        assert any(not np.array_equal(before[k], after[k]) for k in before if k.startswith(part)), part


def test_compiled_update_sees_the_level():
    """The freeze's curriculum level reaches the compiled policy update (an input of it, as use_fail: mx.compile
    freezes any other array it reads at its first trace). With every free world freezing at level 1, the imagined
    objective changes and the compiled update's matches the eager rollout's."""
    import copy

    from supermimic_mlx.dex.pen.learner import PenLearner
    from supermimic_mlx.dex.pen.task import PenCfg

    env = _env(8, mode="trained", seed=2)
    task = copy.copy(env.task)
    task.cfg = dataclasses.replace(PenCfg(), freeze_prob=1.0)
    L = PenLearner(task, 46, LearnerCfg(**{**TINY, "horizon": 4}), ref=env.ref)
    _, _, st = _replay(env, L)
    key, zero = mx.random.key(3), mx.array(0.0)  # lr 0: the update leaves the actor as it is
    rollout = lambda: float(L._rollout(st, zero, key)[0])  # noqa: E731
    update = lambda: float(L._pi_c(st, zero, zero, key)[0])  # noqa: E731  (it also moves the critic's normalizer)
    L.level = 0.0
    off = rollout()
    np.testing.assert_allclose(update(), off, rtol=1e-4)  # the first trace, at level 0
    off = rollout()  # under the moved normalizer
    L.level = 1.0
    on = rollout()
    assert abs(on - off) > 1e-3 * abs(off)
    np.testing.assert_allclose(update(), on, rtol=1e-4)


def test_head_charge_from_recorded_forces():
    """The termination head's input on a recorded transition (its normalizer's, and the true branch with the next
    memory in world-model windows) advances the overcurrent charge with the replay's actuator forces: its charge is
    the one the environment's memory holds after the step. The PD law on the recorded pre-step state gives another."""
    from supermimic_mlx.dex.pen.task import unflatten_memory

    env = _env(8, mode="final", seed=2)
    L = _learner(env, head_true_memory="next")
    rng = np.random.default_rng(1)
    recs = [env.step(mx.array(rng.uniform(-1, 1, (8, 20)).astype(np.float32)))[0] for _ in range(4)]
    r0, r1 = recs[2], recs[3]
    keep = ~r0["done"]
    assert keep.any()
    x, x1, m, a, u, c, tau = (mx.array(r0[k]) for k in ("x", "x1", "m", "action", "u", "c", "tau"))
    xi = mx.array(env.xi)
    ch = slice(58 + 301, 58 + 321)
    want = np.array(unflatten_memory(mx.array(r1["m"]))["charge"])[keep]
    got = np.array(L.true_features(x1, m, a, u, c, tau, xi))[:, ch][keep]
    np.testing.assert_allclose(got, want, atol=1e-6)
    kp, kd = L.gains(xi)
    pd = env.task.pd_torque(x, u, kp, kd, mx.array(env.limits))
    assert np.abs(np.array(L.true_features(x1, m, a, u, c, pd, xi))[:, ch][keep] - want).max() > 1e-4
    _, wm, _ = _replay(env, L)
    _, (_, true) = L._wm_loss(wm, None)
    mask = np.array(wm["mask"])
    for j in range(L.cfg.wm_window - 1):
        live = mask[:, j + 1] > 0
        nxt = np.array(unflatten_memory(wm["m"][:, j + 1])["charge"])
        np.testing.assert_allclose(np.array(true[:, j, ch])[live], nxt[live], atol=1e-5)


def test_imagined_velocity_noise_4x():
    """imag_vel_noise_4x (pen_dexsupermimic): the imagined observation's joint-velocity term is 0.25 (qd + U(+-0.2)),
    4x the simulator's U(+-0.05) on the same draws; the joint-position noise and every other term are unchanged
    (each deviation is from the noise-free observation of the same imagined step)."""
    env = _env(8, mode="trained", seed=3)
    rng = np.random.default_rng(1)
    for _ in range(3):
        rec, _ = env.step(mx.array(rng.uniform(-1, 1, (8, 20)).astype(np.float32)))
    obs = {}
    for name, kw in (("clean", dict(imag_obs_noise=False)), ("sim", {}), ("4x", dict(imag_vel_noise_4x=True))):
        L = _learner(env, horizon=2, **kw)
        seen = []
        L.actor = lambda o, seen=seen: (seen.append(o), mx.zeros((o.shape[0], 20)))[1]
        L.wm = _TrueWorld(rec["x1"], rec["contact"])
        L._rollout(_start(env, rec), mx.array(0.0), mx.random.key(5))
        obs[name] = np.array(seen[1])  # the first imagined observation (of the world model's x1)
    sim, x4 = obs["sim"] - obs["clean"], obs["4x"] - obs["clean"]
    q, qd = slice(89, 109), slice(109, 129)
    np.testing.assert_allclose(x4[:, q], sim[:, q], atol=1e-6)
    assert np.abs(sim[:, q]).max() > 0
    np.testing.assert_allclose(x4[:, qd], 4 * sim[:, qd], atol=1e-6)
    assert 0 < np.abs(sim[:, qd]).max() <= 0.25 * 0.05 + 1e-6 and np.abs(x4[:, qd]).max() <= 0.25 * 0.2 + 1e-6
    rest = np.r_[0:89, 129:155]
    np.testing.assert_array_equal(x4[:, rest], 0.0)
    np.testing.assert_array_equal(sim[:, rest], 0.0)


def test_reorient_options_rejected():
    """The reorient learner's options with nothing to act on in the pen (no imagined pushes, no cube outliers, no cube
    symmetry) are errors, not silently ignored; so is the reorient task's step."""
    from supermimic_mlx.dex.pen.learner import PenLearner

    env = _env(2, mode="final")
    for kw, name in ((dict(imag_push=False), "imag_push"), (dict(imag_obs_outliers=False), "imag_obs_outliers")):
        with pytest.raises(ValueError, match=name):
            PenLearner(env.task, 46, LearnerCfg(**{**TINY, **kw}), ref=env.ref)
    PenLearner(env.task, 46, LearnerCfg(**{**TINY, "imag_obs_noise": False, "imag_obs_outliers": False}), ref=env.ref)
    L = _learner(env)
    _, wm, _ = _replay(env, L, T=6)
    with pytest.raises(ValueError, match="sym"):
        L._wm_loss(dict(wm, sym=mx.zeros((wm["x"].shape[0], 3, 3))), None)
    with pytest.raises(NotImplementedError):
        L.step_task(*[None] * 9)
