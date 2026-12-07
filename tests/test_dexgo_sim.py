"""DexGO's task environment (supermimic_mlx.dex.dexgo.sim): resets into library grasps, the replay record's layout and
its pre-reset fields for a world reset during a step (Review Focus 5), goal chaining, drops, time-out scoring (plan Call
6), unstable worlds, evaluation episodes and curriculum-driven task sampling. The grid helper library's fingers
penetrate their objects, so tests that need an object to stay put pin it (scene.hold_objects)."""

import functools

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx import nprot
from supermimic_mlx.dex.dexgo import env as E
from supermimic_mlx.dex.dexgo import goals as GO
from supermimic_mlx.dex.dexgo import reward as R
from supermimic_mlx.dex.dexgo import scene as sc
from supermimic_mlx.dex.dexgo import sim as S
from supermimic_mlx.dex.dexgo import task as T
from supermimic_mlx.dex.dexgo.objects import test_objects as _test_objects
from tests.dexgo_helpers import grid_library

OBJ = _test_objects()[:2]
CENTRE = np.array(sc.WORKSPACE_CENTRE)
FIELDS = {"x": (76,), "x1": (76,), "u": (26,), "action": (26,), "m": (164,), "hist": (141,), "contact": (26,),
          "pulse": (3,), "xi": (12,), "reward": (), "terminated": (), "done": (), "valid": ()}  # fmt: skip
FLAGS = ("terminated", "done", "valid")


# ------------------------------------------------------------------ helpers
@functools.lru_cache(maxsize=1)
def _lib():
    return grid_library(OBJ)


def _env(n, mode="train", **kw) -> S.DexGoTaskEnv:
    return S.DexGoTaskEnv(n, OBJ, _lib(), seed=kw.pop("seed", 0), mode=mode, nthread=1, **kw)


def _mem(env) -> dict:
    return {k: np.array(v) for k, v in env.mem.items()}


def _pin(env, ids, active=True):
    sc.hold_objects(env.env.batch, env.env.index, np.asarray(ids), active=active)


def _spy_reports(monkeypatch, env) -> list:
    calls = []
    report = env.curriculum.report

    def spy(task, level, success, success_tol):
        calls.append((int(task), int(level), bool(success), bool(success_tol)))
        report(task, level, success, success_tol)

    monkeypatch.setattr(env.curriculum, "report", spy)
    return calls


def _zero(env):
    return np.zeros((env.N, 26), np.float32)


def _current_goal(env, ids, offset=(0.0, 0.0, 0.0)):
    """(target, G_p, G_R): each world's start grasp, and its object's current world pose shifted by offset."""
    s = env.env.state()
    target = np.array([env.specs[w].start for w in ids])
    return target, s["object_pos"][ids] + np.asarray(offset), nprot.quat_to_mat(s["object_quat"][ids])


# ------------------------------------------------------------------ tests
def test_reset_into_library_grasp():
    """Train-mode resets put each world into its episode's start grasp (fingers at finger_q, commands at finger_cmd,
    the object at wrist o C0) with the wrist at the workspace centre in orientations that differ across worlds; the
    memory holds the episode's goal, the curriculum's width of its task and the anchor C0.p."""
    n = 8
    env = _env(n)
    e, s, mem = env.env, env.env.state(), _mem(env)
    lo, hi = e.finger_lo, e.finger_hi
    xi = env.xi
    assert xi.shape == (n, 12) and xi.dtype == np.float32
    for w in range(n):
        spec = env.specs[w]
        g0, gt = env.sampler.grasp(spec.obj, spec.start), env.sampler.grasp(spec.obj, spec.target)
        assert e.object_ids[w] == spec.obj and env.goal_task[w] == spec.task and env.goal_target[w] == spec.target
        assert env.curriculum.unlocked[spec.task]
        np.testing.assert_allclose(s["finger_q"][w], np.clip(g0.finger_q, lo, hi), atol=1e-12)
        np.testing.assert_allclose(s["finger_cmd"][w], np.clip(g0.finger_cmd, lo, hi), atol=1e-12)
        assert np.abs(g0.finger_cmd - g0.finger_q).max() > 0.01  # the command is the grasp's, not finger_q
        np.testing.assert_allclose(s["wrist_pos"][w], CENTRE, atol=1e-12)
        Rw = nprot.quat_to_mat(s["wrist_quat"][w])
        np.testing.assert_allclose(Rw, nprot.quat_to_mat(spec.wrist_quat), atol=1e-9)
        np.testing.assert_allclose(s["object_pos"][w], CENTRE + Rw @ g0.object_in_wrist[:3], atol=1e-6)
        np.testing.assert_allclose(nprot.quat_to_mat(s["object_quat"][w]),
                                   Rw @ nprot.quat_to_mat(g0.object_in_wrist[3:]), atol=1e-6)  # fmt: skip
        # the memory: the goal, the width, the anchor and a fresh episode
        np.testing.assert_allclose(mem["G_p"][w], spec.G_p, atol=1e-6)
        np.testing.assert_allclose(mem["G_R"][w], spec.G_R, atol=1e-6)
        np.testing.assert_allclose(mem["C_p"][w], gt.object_in_wrist[:3], atol=1e-6)
        np.testing.assert_allclose(mem["C_R"][w], nprot.quat_to_mat(gt.object_in_wrist[3:]), atol=1e-6)
        np.testing.assert_allclose(mem["q_goal"][w], gt.finger_q, atol=1e-6)
        assert mem["sigma"][w] == np.float32(env.curriculum.width(spec.task))
        assert env.goal_level[w] == env.curriculum.level[spec.task]
        assert mem["task"][w].tolist() == np.eye(15)[spec.task].tolist() and mem["obj"][w] == spec.obj
        np.testing.assert_allclose(mem["anchor"][w], g0.object_in_wrist[:3], atol=1e-6)
        np.testing.assert_allclose(mem["cmd"][w], s["finger_cmd"][w], atol=1e-6)
        assert mem["contact"][w].tolist() == s["contact"][w].astype(np.float32).tolist()
        assert mem["age"][w] == mem["no_contact"][w] == 0 and not mem["a1"][w].any() and not mem["a2"][w].any()
        np.testing.assert_allclose(xi[w, 5:], T.shape_features(OBJ[spec.obj]), atol=1e-6)
    np.testing.assert_allclose(xi[:, :5], e.context(), rtol=1e-6)
    q = s["wrist_quat"]
    gap = 1 - np.abs(q @ q.T)
    assert gap[~np.eye(n, dtype=bool)].min() > 1e-3  # every pair of wrists turned differently
    assert env.obs_history().shape == (n, 141) and np.isfinite(np.array(env.obs_history())).all()


def test_record_layout(monkeypatch):
    """Review Focus 5. The record's fields, shapes and dtypes are replay_fields'; x1 is the post-step state, u the
    executed action, pulse the env's pulse in the pre-step wrist frame. A world forced to drop (its object teleported
    0.5 m) is reset during the step, and its record still carries the pre-reset xi, memory, observation and state, and
    the step's own x1 (the dropped object), contacts and pulse, not the reset's; the curriculum gets exactly one
    outcome, a failure."""
    n = 16
    env = _env(n)
    calls = _spy_reports(monkeypatch, env)
    _pin(env, np.arange(n))
    fields = env.replay_fields()
    assert {k: v[0] for k, v in fields.items()} == FIELDS
    rng = np.random.default_rng(0)
    a = rng.uniform(-1.5, 1.5, (n, 26)).astype(np.float32)  # partly outside [-1, 1]
    x0, xi0, q0 = R.pack_state(env.env.state()), env.xi, env.env.state()["wrist_quat"]
    m0, h0 = np.array(T.flatten_memory(env.mem)), np.array(env.obs_history())
    rec, info = env.step(a)
    assert set(rec) == set(fields)
    for k, (shape, dtype) in fields.items():
        assert rec[k].shape == (n,) + shape and rec[k].dtype == dtype, k
    assert not rec["done"].any() and rec["valid"].all() and info["ended"] == 0 and info["unstable"] == 0
    s1 = env.env.state()
    np.testing.assert_array_equal(rec["x"], x0)
    np.testing.assert_array_equal(rec["x1"], R.pack_state(s1))
    ac = np.clip(a, -1, 1)
    np.testing.assert_array_equal(rec["action"], ac)
    np.testing.assert_allclose(rec["u"], np.concatenate((0.03 * ac[:, :3], 0.06 * ac[:, 3:6], s1["finger_cmd"]), -1),
                               atol=1e-6)  # fmt: skip
    pulse = env.env.pulse
    assert np.abs(pulse).max() > 0.01
    np.testing.assert_allclose(np.einsum("nij,nj->ni", nprot.quat_to_mat(q0), rec["pulse"]), pulse, atol=1e-5)
    np.testing.assert_array_equal(rec["contact"], s1["contact"].astype(np.float32))
    np.testing.assert_array_equal(rec["m"], m0)
    np.testing.assert_array_equal(rec["hist"], h0)
    np.testing.assert_array_equal(rec["xi"], xi0)
    assert calls == []

    # world 3's object teleported 0.5 m up: a drop, the world reset during the step
    w, others = 3, np.delete(np.arange(n), 3)
    _pin(env, [w], active=False)
    env.env.qpos[w, env.env.index.object_qpos[2]] += 0.5
    x0, xi0 = R.pack_state(env.env.state()), env.xi
    m0, h0 = np.array(T.flatten_memory(env.mem)), np.array(env.obs_history())
    task, level, spec = env.goal_task[w], env.goal_level[w], env.specs[w]
    q0 = env.env.state()["wrist_quat"]
    stepped, env_step = [], env.env.step

    def capture(action):  # the state DexGoEnv.step returns: before any reset
        s = env_step(action)
        stepped.append({k: v.copy() for k, v in s.items()})
        return s

    monkeypatch.setattr(env.env, "step", capture)
    monkeypatch.setattr(E, "PULSE_PROB", 1.0)  # every world is pushed during this step
    rec, info = env.step(_zero(env))
    assert rec["done"][w] and rec["terminated"][w] and rec["valid"][w]
    assert not rec["done"][others].any() and rec["valid"][others].all()
    assert info["ended"] == 1 and info["drops"].tolist() == [True] and info["episode_len"].tolist() == [2]
    assert -31.2 < rec["reward"][w] < -28.9  # the drop's -30
    np.testing.assert_array_equal(rec["x"][w], x0[w])
    np.testing.assert_array_equal(rec["xi"][w], xi0[w])
    np.testing.assert_array_equal(rec["m"][w], m0[w])
    np.testing.assert_array_equal(rec["hist"][w], h0[w])
    assert not np.array_equal(rec["xi"][w], env.xi[w])  # the reset redrew the world's physics
    assert not np.array_equal(rec["m"][w], np.array(T.flatten_memory(env.mem))[w])
    assert not np.array_equal(rec["hist"][w], np.array(env.obs_history())[w])
    assert env.specs[w] is not spec and env.age[w] == 0
    np.testing.assert_array_equal(rec["x1"][others], R.pack_state(env.env.state())[others])
    # the step's own transition: x1 the dropped object, its contacts and pulse, not the reset's
    s1, after = stepped[0], env.env.state()
    np.testing.assert_array_equal(rec["x1"], R.pack_state(s1))
    mw = T.unflatten_memory(mx.array(rec["m"][w]))
    assert R.seg_distance(rec["x1"][w, 40:43], np.array(mw["anchor"]), np.array(mw["C_p"])) > 0.15
    assert not np.allclose(rec["x1"][w], R.pack_state(after)[w], atol=1e-3)
    np.testing.assert_array_equal(rec["contact"][w], s1["contact"][w].astype(np.float32))
    assert after["contact"][w].any() and not np.array_equal(rec["contact"][w], after["contact"][w].astype(np.float32))
    np.testing.assert_allclose(nprot.quat_to_mat(q0[w]) @ rec["pulse"][w], s1["pulse"][w], atol=1e-5)
    assert np.abs(s1["pulse"][w]).max() > 0 and not env.env.pulse[w].any()  # the reset cleared the env's pulse
    assert calls == [(task, level, False, False)]


def test_record_reward_and_memory():
    """The record's reward is reward_np on (x1, the recorded memory, the action, contacts, the env's torques), and the
    next memory is advance()'d from the recorded one; the recorded memory flattens as task.flatten_memory."""
    n = 6
    env = _env(n, seed=1)
    _pin(env, np.arange(n))
    a = np.random.default_rng(1).uniform(-1, 1, (n, 26)).astype(np.float32)
    env.step(a)
    rec, _ = env.step(a[::-1].copy())
    m = {k: np.array(v) for k, v in T.unflatten_memory(mx.array(rec["m"])).items()}
    tau = env.env.state()["finger_tau"]
    nc1 = R.no_contact_np(m["no_contact"], rec["contact"])
    drop = R.drop_np(rec["x1"], m["anchor"], m["C_p"], nc1)
    r, _, _ = R.reward_np(rec["x1"], m, m["sigma"], rec["action"], m["a1"], m["a2"], rec["contact"], tau, drop)
    np.testing.assert_allclose(rec["reward"], r, rtol=1e-5, atol=1e-6)
    nxt = T.DexGoTask.advance(T.unflatten_memory(mx.array(rec["m"])), mx.array(rec["action"]),
                              mx.array(rec["u"][:, 6:]), mx.array(rec["contact"]))  # fmt: skip
    np.testing.assert_allclose(np.array(T.flatten_memory(nxt)), np.array(T.flatten_memory(env.mem)), atol=1e-6)


def test_goal_kernel_wide_changes_only_the_reward():
    """Ruling P3-h: two environments, the paper's reward and the wide goal kernel (W = 4), stepped from the same seed
    with the same actions: every record field but the reward, the success counters and the curriculum's state stay
    identical; the reward differs by the goal term's change alone (reward.goal_kernel_np of the step's E_t and sigma,
    from the recorded memory), by more than 0.01 somewhere. Negative and NaN widths are errors."""
    n = 4
    envs = [_env(n, goal_kernel_wide=w) for w in (0.0, 4.0)]
    assert [e.goal_kernel_wide for e in envs] == [0.0, 4.0]
    for e in envs:
        _pin(e, np.arange(n))
    rng = np.random.default_rng(3)
    gap = 0.0
    for _ in range(6):
        a = rng.uniform(-0.3, 0.3, (n, 26)).astype(np.float32)
        (r0, _), (r4, _) = (e.step(a) for e in envs)
        for k in r0:
            if k != "reward":
                np.testing.assert_array_equal(r0[k], r4[k], err_msg=k)
        m = {k: np.array(v, np.float64) for k, v in T.unflatten_memory(mx.array(r0["m"])).items()}
        E = R.kernel_error_np(R.errors_np(r0["x1"], m))
        dk = R.goal_kernel_np(E, m["sigma"], 4.0) - R.goal_kernel_np(E, m["sigma"])
        np.testing.assert_allclose(r4["reward"].astype(np.float64) - r0["reward"], dk, rtol=0, atol=1e-5)
        gap = max(gap, np.abs(dk).max())
        for k in ("succ", "succ1", "tol_hit", "goal_task", "episode_goals"):
            np.testing.assert_array_equal(getattr(envs[0], k), getattr(envs[1], k), err_msg=k)
    assert envs[0].curriculum.state_dict() == envs[1].curriculum.state_dict()
    assert gap > 0.01, gap
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="goal_kernel_wide"):
            S.DexGoTaskEnv(2, OBJ, _lib(), nthread=1, goal_kernel_wide=bad)


def test_torque_weight_scales_the_torque_term():
    """Ruling P3-t: DexGoTaskEnv(torque_weight=w) stores it (0.01, the paper's, by default) and hands it to reward_np.
    Three environments (weights 0.01, 0.0025, 0) stepped from the same seed with the same actions: every record field
    but the reward is identical, and with the torque term T of the default's reward the others' are r - T + w/0.01 T,
    i.e. r(0.0025) - r(0) = 0.25 (r(0.01) - r(0)), the difference being negative somewhere. Bad weights are errors."""
    n = 4
    assert S.DexGoTaskEnv(2, OBJ, _lib(), nthread=1).torque_weight == 0.01
    envs = [_env(n, torque_weight=w) for w in (0.01, 0.0025, 0.0)]
    assert [e.torque_weight for e in envs] == [0.01, 0.0025, 0.0]
    for e in envs:
        _pin(e, np.arange(n))
    rng = np.random.default_rng(5)
    gap = 0.0
    for _ in range(4):
        a = rng.uniform(-0.3, 0.3, (n, 26)).astype(np.float32)
        (r0, _), (r1, _), (rz, _) = (e.step(a) for e in envs)
        for k in r0:
            if k != "reward":
                np.testing.assert_array_equal(r0[k], r1[k], err_msg=k)
                np.testing.assert_array_equal(r0[k], rz[k], err_msg=k)
        t0 = r0["reward"].astype(np.float64) - rz["reward"]  # the default's torque term
        np.testing.assert_allclose(r1["reward"].astype(np.float64) - rz["reward"], 0.25 * t0, rtol=0, atol=1e-5)
        gap = max(gap, np.abs(t0).max())
    assert gap > 1e-3, gap
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="torque_weight"):
            S.DexGoTaskEnv(2, OBJ, _lib(), nthread=1, torque_weight=bad)


def test_drop_penalty_reaches_reward_np(monkeypatch):
    """Ruling P3-u: DexGoTaskEnv(drop_penalty=p) stores it (-30, the paper's, by default) and hands it to reward_np, as
    the keyword drop_penalty, on every step; positive, NaN and infinite penalties are errors."""
    assert S.DexGoTaskEnv(2, OBJ, _lib(), nthread=1).drop_penalty == -30.0
    n, seen = 4, []
    real = S.rw.reward_np

    def spy(*a, **kw):
        seen.append(kw.get("drop_penalty"))
        return real(*a, **kw)

    monkeypatch.setattr(S.rw, "reward_np", spy)
    for pen in (-30.0, -90.0, 0.0):
        env = _env(n, drop_penalty=pen)
        assert env.drop_penalty == pen
        _pin(env, np.arange(n))
        seen.clear()
        env.step(np.zeros((n, 26), np.float32))
        assert seen and set(seen) == {pen}, (pen, seen)
    for bad in (1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="drop_penalty"):
            S.DexGoTaskEnv(2, OBJ, _lib(), nthread=1, drop_penalty=bad)


def test_wrist_track_reaches_the_env():
    """Ruling P3-m: DexGoTaskEnv hands wrist_track to its DexGoEnv (snap by default), in both modes; an unknown one is
    an error."""
    assert _env(1).wrist_track == _env(1).env.wrist_track == "snap"
    for track in E.WRIST_TRACKS:
        for mode in S.MODES:
            env = _env(1, mode=mode, wrist_track=track)
            assert env.wrist_track == env.env.wrist_track == track
    with pytest.raises(ValueError, match="wrist_track"):
        _env(1, wrist_track="pd")


def test_goal_chain(monkeypatch):
    """With pinned objects and goals set to the current state at sigma 10, the goal is reached after exactly 5 steps
    and chains: the next goal starts from the old target with G0 = the old G*, its task is unlocked and feasible from
    that start, its width the curriculum's, its anchor the measured pC; one success report per world; not done."""
    n = 2
    env = _env(n)
    calls = _spy_reports(monkeypatch, env)
    seen = []
    next_goal = env.sampler.next_goal

    def spy(obj, start, G_p, G_R, task, rng):
        seen.append((obj, start, np.array(G_p), np.array(G_R)))
        return next_goal(obj, start, G_p, G_R, task, rng)

    monkeypatch.setattr(env.sampler, "next_goal", spy)
    ids = np.arange(n)
    _pin(env, ids)
    start, G_p, G_R = _current_goal(env, ids)
    target = []  # the nearest T target of each start (1 cm along the axis): reachable at sigma 10 without moving
    for w in ids:
        obj = env.specs[w].obj
        e = env.sampler.eligible(obj, start[w], "T")
        ax = np.array([env.sampler.grasp(obj, i).axial_meas for i in e])
        target.append(int(e[np.argmin(np.abs(ax - env.sampler.grasp(obj, start[w]).axial_meas))]))
    target = np.array(target)
    assert (target != start).all()
    task = GO.TASKS.index("T")
    env.set_goals(ids, task, target, G_p, G_R, sigma=10.0)
    mem = _mem(env)
    assert (mem["sigma"] == 10).all() and (env.goal_age == 0).all() and (env.succ == 0).all()
    np.testing.assert_allclose(mem["anchor"], R.pack_state(env.env.state())[:, 40:43], atol=1e-7)
    env.curriculum.level = np.arange(15) % 12  # the chained goals' widths and levels differ by task
    for k in range(5):
        rec, info = env.step(_zero(env))
        assert not rec["done"].any()
        assert info["goals"] == (n if k == 4 else 0)
        assert calls == ([] if k < 4 else [(task, 0, True, calls[0][3])] * n)
    assert [s[1] for s in seen] == target.tolist()
    for w in range(n):
        np.testing.assert_array_equal(seen[w][2], G_p[w])
        np.testing.assert_array_equal(seen[w][3], G_R[w])
        t = env.goal_task[w]
        assert env.curriculum.unlocked[t] and env.sampler.has_target(env.specs[w].obj, t)[target[w]]
    mem = _mem(env)
    np.testing.assert_allclose(mem["anchor"], rec["x1"][:, 40:43], atol=0)
    np.testing.assert_allclose(mem["sigma"], [env.curriculum.width(t) for t in env.goal_task], rtol=1e-7)
    assert (env.goal_level == env.goal_task % 12).all()
    for w in range(n):
        gt = env.sampler.grasp(env.specs[w].obj, env.goal_target[w])
        np.testing.assert_allclose(mem["C_p"][w], gt.object_in_wrist[:3], atol=1e-6)
        np.testing.assert_allclose(mem["G_p"][w], env.goal_G_p[w], atol=1e-6)
        assert mem["task"][w].argmax() == env.goal_task[w]
    assert (env.succ == 0).all() and (env.goal_age == 0).all() and (env.episode_goals == 1).all()
    assert (mem["age"] == 5).all() and (env.age == 5).all()  # the episode goes on


def test_success_needs_consecutive_steps(monkeypatch):
    """With E_t scripted per step (sigma 10): a run of 4 steps below sigma broken by one above starts again, so world 0
    reaches its goal at step 10, with tol_hit (5 consecutive steps below 1); world 1, always at E_t = 2, at step 5
    without it."""
    script = {0: [0.5] * 4 + [20.0] + [0.5] * 5, 1: [2.0] * 5 + [20.0] * 5}
    reward_np, step = R.reward_np, [0]

    def scripted(*args, **kw):
        r, terms, E = reward_np(*args, **kw)
        return r, terms, np.array([script[w][step[0]] for w in range(2)])

    monkeypatch.setattr(R, "reward_np", scripted)
    env = _env(2, randomize=False)  # no pulses: see test_timeout_scoring
    calls = _spy_reports(monkeypatch, env)
    ids = np.arange(2)
    _pin(env, ids)
    env.set_goals(ids, "R", *_current_goal(env, ids), sigma=10.0)
    r_task = GO.TASKS.index("R")
    for k in range(10):
        step[0] = k
        rec, info = env.step(_zero(env))
        assert not rec["done"].any() and info["unstable"] == 0
        assert info["goals"] == (1 if k in (4, 9) else 0)
        if k == 4:
            assert env.succ.tolist() == [0, 0] and env.goal_age.tolist() == [5, 0]
    assert calls == [(r_task, 0, True, False), (r_task, 0, True, True)]


def test_chained_task_redraws_then_L(monkeypatch):
    """A chained goal's task is redrawn while it has no eligible target from the reached grasp: with only R feasible
    besides L the draw lands on R or L; with nothing feasible it falls back to L."""
    has_target = GO.GoalSampler.has_target
    for feasible, allowed in (({"R"}, {"R", "L"}), (set(), {"L"})):
        env = _env(2)
        ok = {GO.TASKS.index(t) for t in feasible}
        monkeypatch.setattr(env.sampler, "has_target", lambda obj, task, ok=ok, s=env.sampler: (
            has_target(s, obj, task) & (GO.task_index(task) in ok)))  # fmt: skip
        ids = np.arange(2)
        _pin(env, ids)
        env.set_goals(ids, "T", *_current_goal(env, ids), sigma=10.0)
        for _ in range(5):
            rec, info = env.step(_zero(env))
        assert info["goals"] == 2 and not rec["done"].any()
        assert {GO.TASKS[t] for t in env.goal_task} <= allowed


def test_goal_reached_on_timeout_scored_once(monkeypatch):
    """A goal reached on the episode's last step is reported once, as a success: its time-out scores nothing more."""
    monkeypatch.setattr(S, "MIN_SCORED_GOAL", 1)
    env = _env(2, max_steps=5)
    calls = _spy_reports(monkeypatch, env)
    ids = np.arange(2)
    _pin(env, ids)
    env.set_goals(ids, "G", *_current_goal(env, ids), sigma=10.0)
    for _ in range(5):
        rec, info = env.step(_zero(env))
    assert rec["done"].all() and not rec["terminated"].any()
    assert info["goals"] == 2 and info["episode_goals"].tolist() == [1, 1]
    g = GO.TASKS.index("G")
    assert [c[:3] for c in calls] == [(g, 0, True)] * 2


def test_goal_reached_on_a_drop_step_is_a_failure(monkeypatch):
    """E_t scripted below sigma (and below 1) on every step; world 0's object leaves the hand before the 5th step, so
    its 5th step below sigma is also a drop: the drop wins, world 0's goal gets exactly one report, a failure with no
    success at tolerance either; world 1 reaches its goal on the same step."""
    reward_np = R.reward_np

    def scripted(*args, **kw):
        r, terms, E = reward_np(*args, **kw)
        return r, terms, np.full_like(E, 0.5)

    monkeypatch.setattr(R, "reward_np", scripted)
    env = _env(2, randomize=False)
    calls = _spy_reports(monkeypatch, env)
    ids = np.arange(2)
    _pin(env, ids)
    env.set_goals(ids, ["R", "T"], *_current_goal(env, ids), sigma=10.0)
    for k in range(5):
        if k == 4:
            _pin(env, [0], active=False)
            env.env.qpos[0, env.env.index.object_qpos[2]] += 0.5
        rec, info = env.step(_zero(env))
    assert rec["terminated"].tolist() == [True, False] and rec["done"].tolist() == [True, False]
    assert info["goals"] == 1 and info["drops"].tolist() == [True] and info["episode_goals"].tolist() == [0]
    assert calls == [(GO.TASKS.index("T"), 0, True, True), (GO.TASKS.index("R"), 0, False, False)]


def test_drop_ends_episode(monkeypatch):
    """An open hand lets the object fall: the step that detects it is terminated with the -30 drop in its reward, the
    world starts a new episode (age 0), the curriculum gets a failure for the dropped goal. Up to 80 steps: with the
    elliptic cone (ruling P3-e) world 0's object slides out of the open fingers, still touching 4-5 links, and passes
    the drop distance at step 45 (step 5 with the pyramidal cone)."""
    n = 2
    env = _env(n)
    calls = _spy_reports(monkeypatch, env)
    a = _zero(env)
    a[:, 6:] = -1.0  # open every finger
    for _ in range(80):
        task, level = env.goal_task.copy(), env.goal_level.copy()
        rec, info = env.step(a)
        if rec["terminated"].any():
            break
    assert rec["terminated"].any() and info["unstable"] == 0
    for w in np.flatnonzero(rec["terminated"]):
        assert rec["done"][w] and rec["valid"][w]
        assert -31.2 < rec["reward"][w] < -28.9
        assert env.age[w] == 0 and np.array(env.mem["age"])[w] == 0
        assert (int(task[w]), int(level[w]), False, False) in calls
    assert len(calls) == int(rec["terminated"].sum())


def test_timeout_scoring(monkeypatch):
    """max_steps 40, MIN_SCORED_GOAL 20, pinned objects, unreachable goals: at the time-out a goal 40 steps old counts
    as a failure, one 10 steps old is discarded; done and not terminated. (No pulses: over 40 steps the grid grasps'
    penetrating fingers can chatter past the 80 rad/s instability bound against a pinned object; asserted below.)"""
    monkeypatch.setattr(S, "MIN_SCORED_GOAL", 20)
    env = _env(2, max_steps=40, randomize=False)
    calls = _spy_reports(monkeypatch, env)
    _pin(env, [0, 1])
    task = GO.TASKS.index("T")
    env.set_goals([0, 1], task, *_current_goal(env, [0, 1], (0.2, 0.0, 0.0)), sigma=0.5)
    for k in range(40):
        if k == 30:
            env.set_goals([1], "L", *_current_goal(env, [1], (0.0, 0.2, 0.0)), sigma=0.5)
        rec, info = env.step(_zero(env))
        assert info["unstable"] == 0, "fixture: a pinned grid grasp went unstable"
        assert rec["done"].any() == (k == 39)
    assert rec["done"].all() and not rec["terminated"].any() and rec["valid"].all()
    assert info["ended"] == 2 and info["episode_len"].tolist() == [40, 40] and not info["drops"].any()
    assert not info["episode_unstable"].any() and not any(info["unstable_causes"].values())
    assert calls == [(task, 0, False, False)]
    assert (env.age == 0).all()


def test_unstable_world(monkeypatch):
    """NaN injected into one world's object velocity: MuJoCo resets that world during the step; its record is invalid
    and terminated, its episode is not scored (even with MIN_SCORED_GOAL 1), the world starts a new episode."""
    monkeypatch.setattr(S, "MIN_SCORED_GOAL", 1)
    n = 4
    env = _env(n)
    calls = _spy_reports(monkeypatch, env)
    _pin(env, np.arange(n))
    env.step(_zero(env))
    spec = env.specs[2]
    env.env.qvel[2, env.env.index.object_dof[0]] = np.nan
    rec, info = env.step(_zero(env))
    assert not rec["valid"][2] and rec["terminated"][2] and rec["done"][2]
    assert rec["valid"][[0, 1, 3]].all() and not rec["done"][[0, 1, 3]].any()
    assert info["unstable"] == 1 and info["ended"] == 1 and not info["drops"].any()
    assert info["episode_unstable"].tolist() == [True]  # the trainer's ep_len leaves it out
    # by cause (M1): the injected NaN in the pre-step state x, then MuJoCo's reset as a clock behind and its warning
    assert info["unstable_causes"] == {"nonfinite": 1, "far": 0, "fast": 0, "clock": 1, "warning": 1}
    assert np.isfinite(info["reward"])
    assert calls == []
    assert env.specs[2] is not spec and env.age[2] == 0 and not env.env.unstable().any()
    rec, _ = env.step(_zero(env))
    assert rec["valid"].all()


def test_eval_episode_outcomes(monkeypatch):
    """Evaluation: no randomization or noise; three worlds run five queued specs, with eval_ok_np scripted per spec by
    episode step. Default success ends an episode at the 5th consecutive OK, relaxed success is recorded on the way,
    max_steps ends an episode unsuccessfully, a drop is reported; every spec finishes exactly once, then worlds idle
    (invalid records, no outcomes)."""
    env = _env(3, mode="eval", max_steps=12)
    assert env.curriculum is None and not env.env.randomize and not env.obs_noise and not env.active.any()
    rng = np.random.default_rng(3)
    specs = [env.sampler.episode(i % 2, t, rng) for i, t in enumerate(("TL", "RL", "GL", "RTGL", "TGL"))]
    big = range(1, 100)
    script = {
        0: (range(3, 100), big),  # default OK from step 3: success at 7; relaxed success at 5
        1: ((), range(2, 5)),  # 3 relaxed OKs: nothing; time-out
        2: ((), ()),  # dropped at step 3
        3: ((), range(4, 9)),  # relaxed success at 8; time-out
        4: (range(1, 5), big),  # 4 default OKs, then none: relaxed success only; time-out
    }
    index = {id(s): i for i, s in enumerate(specs)}
    crit = []

    def scripted(x, goal, contact, criteria):
        crit.append(criteria)
        out = np.zeros(env.N, bool)
        for w in range(env.N):
            i = index.get(id(env.specs[w]))
            if i is not None and env.active[w]:
                out[w] = env.age[w] in script[i][0 if criteria == "default" else 1]
        return out

    monkeypatch.setattr(R, "eval_ok_np", scripted)
    env.start_episodes(np.arange(3), specs)
    assert env.active.all() and len(env.queue) == 2 and [env.specs[w] for w in range(3)] == specs[:3]
    _pin(env, np.arange(3))
    finished, idle_seen = [], False
    for k in range(40):
        if k == 2:  # world 2's object leaves the hand before step 3
            _pin(env, [2], active=False)
            env.env.qpos[2, env.env.index.object_qpos[2]] += 0.5
        active = env.active.copy()
        rec, info = env.step(_zero(env))
        assert not (rec["valid"] & ~active).any()
        idle_seen |= bool((~active).any())
        if k == 4:  # relaxed success recorded while spec 0's episode goes on
            assert env.relaxed_hit[0] and env.active[0] and env.specs[0] is specs[0]
            assert not any(f["spec"] is specs[0] for f in finished)
        finished += info["finished"]
        assert info["ended"] == len(info["finished"])
        _pin(env, np.flatnonzero(env.active & (env.age == 0)))  # newly started episodes
        if not env.active.any():
            break
    assert set(crit) == {"default", "relaxed"} and idle_seen
    assert sorted(index[id(f["spec"])] for f in finished) == [0, 1, 2, 3, 4]
    got = {index[id(f["spec"])]: (f["success_default"], f["success_relaxed"], f["drop"], f["unstable"], f["steps"])
           for f in finished}  # fmt: skip
    assert got == {0: (True, True, False, False, 7), 1: (False, False, False, False, 12),
                   2: (False, False, True, False, 3), 3: (False, True, False, False, 12),
                   4: (False, True, False, False, 12)}  # fmt: skip
    assert not env.queue


def test_idle_eval_worlds_do_not_restart(monkeypatch):
    """Eval worlds without an episode run the idle episode with no time limit or success: with every step scripted as
    meeting both criteria and max_steps 6, the active world ends with success at step 5 and idles; idle worlds never
    restart (their age keeps counting), never end, their records are invalid and they report nothing."""
    monkeypatch.setattr(R, "eval_ok_np", lambda x, goal, contact, criteria: np.ones(len(x), bool))
    env = _env(3, mode="eval", max_steps=6)
    spec = env.sampler.episode(1, "RTGL", np.random.default_rng(0))
    env.start_episodes([0], [spec])
    _pin(env, np.arange(3))
    idle = env.specs[1]
    assert env.active.tolist() == [True, False, False] and env.specs[2] is idle
    finished = []
    for k in range(12):
        rec, info = env.step(_zero(env))
        finished += info["finished"]
        if k == 4:
            _pin(env, [0])  # world 0 now idles
        assert info["unstable"] == 0, "fixture: a pinned grid grasp went unstable"
        assert info["ended"] == len(info["finished"]) == (1 if k == 4 else 0)
        assert not rec["done"][1:].any() and not rec["valid"][1:].any() and (env.age[1:] == k + 1).all()
        if k > 4:
            assert not rec["valid"][0] and not rec["done"][0]
    assert env.specs[1] is idle and env.specs[0] is idle and not env.active.any() and env.age[0] == 7
    assert [f["spec"] for f in finished] == [spec]
    assert finished[0]["success_default"] and finished[0]["success_relaxed"] and finished[0]["steps"] == 5


def test_eval_independent_of_batch_and_slot():
    """An evaluation episode's records and outcome depend on neither the batch size nor the world slot: a spec queued
    behind another in a 1-world environment and the same spec alone in world 2 of 3 give identical records."""
    rng = np.random.default_rng(0)
    sampler = GO.GoalSampler(_lib(), OBJ)
    s0, s1 = sampler.episode(0, "RG", rng), sampler.episode(1, "L", rng)

    def run(n, ids, specs, steps):
        env = _env(n, mode="eval", max_steps=8)
        env.start_episodes(ids, specs)
        recs, outcome = [], None
        for _ in range(steps):
            w = [i for i in range(n) if env.specs[i] is s1 and env.active[i]]
            rec, info = env.step(np.full((n, 26), 0.1, np.float32))
            if w:
                recs.append({k: v[w[0]].copy() for k, v in rec.items()})
            outcome = next((f for f in info["finished"] if f["spec"] is s1), outcome)
        return recs, outcome

    a, outcome_a = run(1, [0], [s0, s1], 16)
    b, outcome_b = run(3, [2], [s1], 8)
    assert len(a) == len(b) > 0 and outcome_a is not None
    for ra, rb in zip(a, b):
        for k in ra:
            np.testing.assert_array_equal(ra[k], rb[k], err_msg=k)
    assert outcome_a == outcome_b


def test_task_sampling_follows_curriculum():
    """Over 500 resets (max_steps 1: every world restarts every step) under a curriculum whose levels and unlocked
    combinations change between steps: every sampled task is unlocked, and each goal's sigma is its task's width when
    the goal started."""
    n = 50
    env = _env(n, max_steps=1, seed=2)
    cur, rng = env.curriculum, np.random.default_rng(5)
    single = np.array([len(t) == 1 for t in GO.TASKS])
    seen = set()
    for _ in range(10):
        cur.level = rng.integers(0, 12, 15)
        cur.unlocked = single | (rng.random(15) < 0.4)
        widths = np.array([cur.width(i) for i in range(15)], np.float32)
        rec, info = env.step(_zero(env))
        assert rec["done"].all() and info["ended"] == n
        tasks = env.goal_task
        assert cur.unlocked[tasks].all()
        assert (np.array(env.mem["sigma"]) == widths[tasks]).all()
        assert (env.goal_level == cur.level[tasks]).all()
        seen |= set(tasks.tolist())
    assert len(seen) >= 8  # the draws cover many tasks, combinations included
    assert seen - set(np.flatnonzero(single).tolist())


def test_rejects_objects_without_grasps():
    lib = dict(_lib())
    lib[OBJ[1].oid] = []
    with pytest.raises(ValueError, match="grasps"):
        S.DexGoTaskEnv(2, OBJ, lib, nthread=1)
    with pytest.raises(ValueError, match="mode"):
        S.DexGoTaskEnv(2, OBJ, _lib(), mode="play", nthread=1)


def test_wrist_pos_step_reaches_the_env_and_the_task():
    """Ruling P3-p: DexGoTaskEnv hands wrist_pos_step to its DexGoEnv and its DexGoTask (0.03 by default); a bad one is
    an error."""
    env = _env(1)
    assert env.wrist_pos_step == env.env.wrist_pos_step == env.task.wrist_pos_step == 0.03
    for mode in S.MODES:
        env = _env(1, mode=mode, wrist_pos_step=0.015)
        assert env.wrist_pos_step == env.env.wrist_pos_step == env.task.wrist_pos_step == 0.015
    with pytest.raises(ValueError, match="wrist_pos_step"):
        _env(1, wrist_pos_step=0.0)
