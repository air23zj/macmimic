"""The pen-spin environment (supermimic_mlx.dex.pen.sim.PenEnv) and evaluator (supermimic_mlx.dex.pen.evaluate): clip
ends are time-outs, the pose terms read the pen one physics substep stale (as mjlab's derived fields), unstable worlds
are reset and kept out of the replay, the evaluation modes, and the released pen actor's upstream numbers."""

import math
import os

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.dex import assets as A
from supermimic_mlx.dex.pen.clips import PEN_DIR

pytestmark = pytest.mark.skipif(
    not (PEN_DIR / "clips" / "03_continuous_multi_axis" / "index.json").exists(),
    reason="the pen-spin clips are missing: run tools/download_dex_assets.sh first",
)

ACTOR = os.path.join(A.DATA_DIR, "upstream", "model_hand2_pen_spin_8000_actor.npz")


def _env(n, **kw):
    from supermimic_mlx.dex.pen.sim import PenEnv

    return PenEnv(n, nthread=2, **kw)


def _palm_frame(env, pos_w, quat_w=None):
    """World positions (N, ..., 3) and orientations (N, 4) -> the palm frame of each world."""
    from supermimic_mlx.dex.sim import _quat_to_mat

    pp, pR = env.aux[:, :3], env.aux[:, 3:].reshape(-1, 3, 3)
    p = np.einsum("nji,n...j->n...i", pR, pos_w - pp.reshape((-1,) + (1,) * (pos_w.ndim - 2) + (3,)))
    return p if quat_w is None else (p, np.swapaxes(pR, -1, -2) @ _quat_to_mat(quat_w))


def test_reference_end_is_a_timeout():
    """A world started 3 frames before its clip's end is rewarded on the clip's last two frames, never the next clip's,
    then ends as a time-out (reference_end: a clip completed), not a drop; the record matches replay_fields()."""
    from supermimic_mlx.dex.pen.events import Starts

    env = _env(2, mode="trained")
    st = env.store
    calm = [np.linalg.norm(st.pen_ang_vel[s + n - 3]) + np.linalg.norm(st.pen_lin_vel[s + n - 3])
            for s, n in zip(st.clip_start, st.clip_len)]  # fmt: skip
    k = int(np.argmin(calm))
    start, length = int(st.clip_start[k]), int(st.clip_len[k])
    env.reset_all(Starts(np.array([k, k]), np.array([length - 3, 0]), np.array([0, 0])))
    zero = mx.zeros((2, 20))
    rec, info = env.step(zero)
    assert not rec["done"].any() and info["ended"] == 0
    assert rec["ref"][0] == start + length - 2 and rec["ref"][1] == start + 1
    rec, info = env.step(zero)
    assert rec["ref"][0] == start + length - 1  # the clip's last frame
    assert rec["done"][0] and not rec["terminated"][0] and rec["valid"][0]
    assert not rec["done"][1]
    assert info["ended"] == 1 and info["episode_goals"].tolist() == [1] and info["drops"].tolist() == [False]
    assert info["episode_len"].tolist() == [2]
    fields = env.replay_fields()
    assert set(rec) == set(fields)
    for name, (shape, dtype) in fields.items():
        assert rec[name].shape == (2,) + shape and rec[name].dtype == dtype, name
    np.testing.assert_array_equal(rec["push"], 0.0)  # the pen's disturbances are wrenches, not state kicks
    np.testing.assert_array_equal(rec["tau"], info["tau"])  # the actuator forces of the step's last substep


def test_reward_reads_stale_pose():
    """The pose terms read what mjlab's terms read: the pen and link poses MuJoCo derived at the start of the last
    physics substep, i.e. the bound xpos / xquat after batch.step with stage NONE (also what the pen pulse reads), not
    the post-step pose; the step's reward and frame are the task model's on that recorded stale pose."""
    from supermimic_mlx.dex.pen.task import unflatten_memory

    env = _env(4, seed=1, mode="final")
    xpos, xquat = env.batch.bind("xpos"), env.batch.bind("xquat")  # outputs: bound before the steps
    seen = []
    disturb = env.events.disturb

    def spy(step, age):  # the orientation the pen pulse reads, at the time it reads it
        seen.append(env.events._xquat[:, env.events.ix.pen_body].copy())
        return disturb(step, age)

    env.events.disturb = spy
    rng = np.random.default_rng(0)
    for _ in range(3):
        rec, info = env.step(mx.array(rng.uniform(-0.5, 0.5, (4, 20)).astype(np.float32)))
    xs, x1 = info["x_pose"], rec["x1"]
    pen = env.events.ix.pen_body
    keep = ~rec["done"]  # a reset rewrites its world's state after the step
    assert keep.any()
    p, R = _palm_frame(env, xpos[:, pen], xquat[:, pen])
    np.testing.assert_allclose(xs[keep, 40:43], p[keep], atol=1e-6)
    np.testing.assert_allclose(xs[keep, 43:52], R[keep].reshape(-1, 9), atol=1e-6)
    links = _palm_frame(env, xpos[:, env.events.ix.link_bodies])
    np.testing.assert_allclose(np.array(env.task.links(mx.array(xs[:, :20])))[keep], links[keep], atol=1e-5)
    _, R_pulse = _palm_frame(env, xpos[:, pen], seen[-1])
    np.testing.assert_allclose(xs[:, 43:52], R_pulse.reshape(-1, 9), atol=1e-6)
    assert np.abs(xs[:, 40:52] - x1[:, 40:52]).max() > 1e-4  # one substep apart: not the post-step pose
    mem0 = unflatten_memory(mx.array(rec["m"]))
    ref1 = env.ref.lookup(mem0["time"], mem0["start"], mem0["length"])
    np.testing.assert_array_equal(np.array(ref1["frame"]), rec["ref"])
    args = (ref1, mem0, mx.array(rec["action"]), mx.array(info["tau"]), mx.array(rec["contact"]), mx.array(env.limits))
    r, _ = env.task.reward(mx.array(xs), mx.array(x1), *args)
    np.testing.assert_allclose(np.array(r), rec["reward"], rtol=1e-6, atol=1e-7)
    r_fresh, _ = env.task.reward(mx.array(x1), mx.array(x1), *args)
    assert np.abs(np.array(r_fresh) - rec["reward"]).max() > 1e-6
    np.testing.assert_array_equal(np.array(env.task.terminated(mx.array(xs), ref1)), rec["terminated"])


def test_wrench_is_the_previous_steps_disturbance():
    """The record's wrench is the one acting during the step's physics: for a world that went on, what events.disturb
    wrote after the previous step's physics; zero for a world reset after the previous step (MuJoCo's reset clears its
    xfrc_applied, even when disturb had just written a pulse or bump) and on the first step after reset_all."""
    from supermimic_mlx.dex.pen.events import Starts

    N = 8
    env = _env(N, seed=2, mode="final")
    k = int(np.argmax(env.store.clip_len))
    n = int(env.store.clip_len[k])
    t0 = np.array([n - 4] + [10 * i for i in range(1, N)])  # world 0 completes its clip on the 3rd step
    env.reset_all(Starts(np.full(N, k), t0, np.zeros(N, np.int64)))
    written, disturb = [], env.events.disturb
    env.events.disturb = lambda step, age: written.append(disturb(step, age)) or written[-1]
    rng = np.random.default_rng(0)
    recs = [env.step(mx.array(rng.uniform(-0.3, 0.3, (N, 20)).astype(np.float32)))[0] for _ in range(80)]
    np.testing.assert_array_equal(recs[0]["wrench"], 0.0)
    assert recs[2]["done"][0]
    cleared = carried = 0
    for t in range(1, len(recs)):
        prev = written[t - 1].reshape(N, -1).astype(np.float32)  # the record is float32
        for i in range(N):
            if recs[t - 1]["done"][i]:
                np.testing.assert_array_equal(recs[t]["wrench"][i], 0.0)
                cleared += bool(np.abs(prev[i]).max() > 0)
            else:
                np.testing.assert_array_equal(recs[t]["wrench"][i], prev[i])
                carried += bool(np.abs(prev[i]).max() > 0)
    assert cleared > 0 and carried > 0, (cleared, carried)


@pytest.mark.parametrize("bad", [math.nan, 1e12])
def test_unstable_world_is_reset_and_invalid(bad):
    """A NaN (or beyond MuJoCo's 1e10 bound, which MuJoCo answers by resetting the world to its defaults) joint velocity
    in one world: its row is invalid and terminated, the world is reset onto the reference, it reports no outcome to
    the start sampler, and every other world, the memory and the next observation stay finite."""
    from supermimic_mlx.dex.pen.events import Starts
    from supermimic_mlx.dex.pen.task import flatten_memory

    env = _env(4, mode="trained")
    z = np.zeros(4, np.int64)
    env.reset_all(Starts(z, z, z))
    zero = mx.zeros((4, 20))
    for _ in range(3):
        rec, _ = env.step(zero)
    assert rec["valid"].all() and not rec["done"].any()
    env.qvel[1, env.task.dadr[3]] = bad
    trials = env.events._pending[0].sum()
    rec, info = env.step(zero)
    assert rec["valid"].tolist() == [True, False, True, True]
    assert rec["done"].tolist() == [False, True, False, False] and rec["terminated"][1]
    assert info["unstable"] == 1 and info["drops"].tolist() == [True]
    assert env.events._pending[0].sum() == trials  # no sampler outcome for an unstable episode
    assert env.age[1] == 0 and np.isfinite(env.state()).all()
    assert np.isfinite(np.array(flatten_memory(env.mem))).all() and np.isfinite(np.array(env.obs_history())).all()
    rec, info = env.step(zero)
    assert rec["valid"].all() and info["unstable"] == 0


def test_modes():
    """trained: the checkpoint's curriculum level (0 at the release's 20,064 steps); final: 1; play: no randomization
    (nominal context, no encoder bias), every world on frame 0 held for 1 s, the true pen pose without noise, and
    only the 0.20 m position termination."""
    from supermimic_mlx.dex.pen.task import axis_points

    assert _env(2, mode="trained").level == 0.0
    assert _env(2, mode="final").level == 1.0
    play, again = _env(3, mode="play"), _env(3, mode="play", seed=5)
    assert play.level == 0.0
    nominal = np.concatenate(([1, 1, 1, 1, 0.7, 8 / 9], np.ones(40))).astype(np.float32)
    np.testing.assert_allclose(play.xi, np.broadcast_to(nominal, play.xi.shape), atol=1e-6)
    assert not play.bias.any()
    np.testing.assert_array_equal(np.array(play.mem["time"]), -49)  # 50 held steps; the first observation shows 1
    x = mx.array(play.state())
    pts = axis_points(x[:, 40:43], x[:, 43:52].reshape(-1, 3, 3), 0.10, 0.15).reshape(-1, 6)
    obs = np.array(play.obs_history())
    np.testing.assert_allclose(obs[:, 129:135], np.array(pts), atol=1e-6)
    np.testing.assert_allclose(obs[:, 89:109], play.state()[:, :20] - np.array(play.task.default_q), atol=1e-6)
    assert play.task.cfg.max_pos_error == 0.20 and math.isinf(play.task.cfg.max_shaft_deg)
    np.testing.assert_array_equal(np.array(again.mem["time"]), -49)


@pytest.mark.skipif(
    not os.path.exists(ACTOR), reason="the released pen actor is missing (tools/convert_dex_checkpoint.py)"
)
def test_release_trained_mode():
    """The released pen actor in this simulator, in upstream's evaluator protocol (64 worlds x 2,000 steps, seeds 0 / 1,
    the training config at the checkpoint's curriculum): clips completed and drops per world-minute and the tracking
    errors of upstream's evaluation (3.73 / 3.98 clips, 2.09 / 1.36 drops, 1.14 / 1.09 cm, 8.6 / 7.8 deg)."""
    from supermimic_mlx.dex.networks import load_upstream_actor
    from supermimic_mlx.dex.pen.evaluate import evaluate_pen

    actor, _ = load_upstream_actor(ACTOR)
    r = [evaluate_pen(actor, 64, 2000, s, "trained") for s in (0, 1)]
    g = np.mean([x["goals_per_world_minute"] for x in r])
    d = np.mean([x["drops_per_world_minute"] for x in r])
    assert abs(g - 3.86) / 3.86 < 0.15 and d < 2.4, r
    assert np.mean([x["pos_err_cm"] for x in r]) < 1.3 and np.mean([x["shaft_err_deg"] for x in r]) < 9.5, r
