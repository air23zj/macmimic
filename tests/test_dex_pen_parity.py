"""Pen-spin parity with upstream's mjlab: the port's task model, fed the inputs upstream's managers used (a local dump of
Dex-Supermimic's pen task, i.e. Wuji's tasks/pen_spin, with the released pen actor:
data/third_party/ref_eval/pen_parity_dump.py, 16 worlds x 400 steps at curriculum 1.0), reproduces the reference
playback, the controller, every reward term, the terminations and the critic / policy observations.

mjlab's terms read derived quantities (xpos, xquat) one physics substep stale: they are those of the state at the start
of the last substep, which the dump records (qpos_stale) and the port receives as x_pose."""

import os

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.dex import assets

DUMP = os.path.join(assets.DATA_DIR, "..", "third_party", "ref_eval", "results", "pen_parity.npz")
EXACT = ("joint_pos", "action_rate", "torque", "overcurrent", "finger_collision")
POSE = ("object_pos", "object_rot", "link_pos")


@pytest.fixture(scope="module")
def setup():
    if not os.path.exists(DUMP):
        pytest.skip("local upstream dump not present")
    from supermimic_mlx.dex.pen.clips import ClipStore, load_recipe
    from supermimic_mlx.dex.pen.task import PenReference, PenTask
    from supermimic_mlx.dex.scene import build_model

    z = np.load(DUMP, allow_pickle=True)
    m = build_model("hand2-pen-spin")
    task = PenTask(m)
    assert list(z["joint_names"]) == [n.removeprefix("robot/") for n in task.joint_names]
    sensordata = z["sensordata"]
    ours = [m.sensor(i).name for i in range(m.nsensor)]
    if list(z["sensor_names"]) != ours:  # place upstream's sensors at this scene's addresses by name
        adr = dict(zip(z["sensor_names"], z["sensor_adr"]))
        full = np.zeros(sensordata.shape[:-1] + (m.nsensordata,), sensordata.dtype)
        for i, name in enumerate(ours):
            if name in adr:
                a0, n0 = int(m.sensor_adr[i]), int(m.sensor_dim[i])
                full[..., a0 : a0 + n0] = sensordata[..., adr[name] : adr[name] + n0]
        sensordata = full
    store = ClipStore(load_recipe("03"), assets.PEN_MOUNT_POS, assets.PEN_MOUNT_QUAT)
    return z, m, task, sensordata, store, PenReference(store)


def _state(task, qpos, qvel, mocap_pos, mocap_quat):
    """Palm-frame states (N, 58) from MuJoCo qpos / qvel (the palm is the hand's mocap root)."""
    from supermimic_mlx.dex.sim import _quat_to_mat

    pp, pR = mocap_pos[:, 0], _quat_to_mat(mocap_quat[:, 0])
    RpT = np.swapaxes(pR, -1, -2)
    a, d = task.pen_qadr, task.pen_dadr
    quat = qpos[:, a + 3 : a + 7] / np.linalg.norm(qpos[:, a + 3 : a + 7], axis=-1, keepdims=True)
    R = RpT @ _quat_to_mat(quat)
    x = np.concatenate((qpos[:, task.qadr], qvel[:, task.dadr], np.einsum("nij,nj->ni", RpT, qpos[:, a : a + 3] - pp),
                        R.reshape(-1, 9), np.einsum("nij,nj->ni", RpT, qvel[:, d : d + 3]),
                        np.einsum("nij,nj->ni", R, qvel[:, d + 3 : d + 6])), -1)  # fmt: skip
    return mx.array(x.astype(np.float32))


def _f(v):
    return mx.array(np.asarray(v, np.float32))


def test_reference_matches_upstream(setup):
    """The dump's reference at its recorded frame ids equals the clip store's (the rebasing and finite differences)
    and the port's palm-frame lookup from (time, start, length) (the clamp and the first-frame hold)."""
    from supermimic_mlx.dex.sim import _quat_to_mat

    z, _, _, _, store, ref = setup
    frame = z["frame"].reshape(-1)
    held = z["holding"].reshape(-1)
    np.testing.assert_array_equal(frame, store.index(np.searchsorted(store.clip_start, z["start"].reshape(-1)),
                                                     z["time_steps"].reshape(-1)))  # fmt: skip
    np.testing.assert_allclose(store.qpos[frame], z["ref_q"].reshape(-1, 20), atol=1e-5)
    np.testing.assert_allclose(store.qvel[frame] * ~held[:, None], z["ref_qd"].reshape(-1, 20), atol=1e-5)
    np.testing.assert_allclose(store.link_pos[frame], z["ref_links"].reshape(-1, 21, 3), atol=1e-5)
    np.testing.assert_allclose(store.pen_lin_vel[frame] * ~held[:, None], z["ref_lin_vel_w"].reshape(-1, 3), atol=1e-4)
    np.testing.assert_allclose(store.pen_ang_vel[frame] * ~held[:, None], z["ref_ang_vel_w"].reshape(-1, 3), atol=1e-4)
    pose = z["ref_pose"].reshape(-1, 7)  # wrist-local upstream; the store holds it placed on the mount
    mR = _quat_to_mat(np.array(assets.PEN_MOUNT_QUAT) / np.linalg.norm(assets.PEN_MOUNT_QUAT))
    np.testing.assert_allclose(store.pen_pos[frame], np.array(assets.PEN_MOUNT_POS) + pose[:, :3] @ mR.T, atol=1e-5)
    np.testing.assert_allclose(_quat_to_mat(store.pen_quat[frame]), mR @ _quat_to_mat(pose[:, 3:]), atol=1e-5)
    r = ref.lookup(_f(z["time_steps"].reshape(-1)), _f(z["start"].reshape(-1)), _f(z["length"].reshape(-1)))
    np.testing.assert_array_equal(np.array(r["frame"]), frame)
    np.testing.assert_allclose(np.array(r["p"]), pose[:, :3], atol=1e-5)
    np.testing.assert_allclose(np.array(r["R"]), _quat_to_mat(pose[:, 3:]), atol=1e-5)
    np.testing.assert_allclose(np.array(r["q"]), z["ref_q"].reshape(-1, 20), atol=1e-5)
    np.testing.assert_allclose(np.array(r["qd"]), z["ref_qd"].reshape(-1, 20), atol=1e-5)
    np.testing.assert_allclose(np.array(r["links"]), z["ref_links"].reshape(-1, 21, 3), atol=1e-5)


def test_controller_matches_upstream(setup):
    """SingleHandResidualEMAAction: the EMA of the clipped residual on the reference, minus the encoder bias, with the
    frozen joints (an active mask on a world with a valid previous target) held at the last executed target."""
    z, _, task, _, _, _ = setup
    frozen = (z["mask_active"] & z["held_valid"])[..., None] & z["mask_dofs"]
    assert frozen.any()
    target, c = task.controller(_f(z["action"]), _f(z["c_prev"]), _f(z["ctl_q_ref"]), _f(z["ctl_bias"]),
                                frozen=mx.array(frozen), held=_f(z["held"]))  # fmt: skip
    np.testing.assert_allclose(np.array(c), z["c"], atol=1e-6)
    np.testing.assert_allclose(np.array(target), z["target"], atol=1e-6)
    np.testing.assert_array_equal(z["ctl_frame"], z["frame"])  # the controller tracks the frame the step is rewarded on


def test_reward_terms_match_upstream(setup):
    z, m, task, sensordata, _, ref = setup
    names = list(z["term_names"])
    T = z["qpos"].shape[0]
    ours, theirs = {n: [] for n in names}, {n: [] for n in names}
    drops, ends, unstable = [], [], []
    for t in range(T):
        mp, mq = z["mocap_pos"][t], z["mocap_quat"][t]
        x1 = _state(task, z["qpos"][t], z["qvel"][t], mp, mq)
        x_pose = _state(task, z["qpos_stale"][t], z["qvel_stale"][t], mp, mq)
        ref1 = ref.lookup(_f(z["time_steps"][t]), _f(z["start"][t]), _f(z["length"][t]))
        mem = task.reset_memory(x1.shape[0])
        mem.update(a1=_f(z["prev_action"][t]), a2=_f(z["prev_prev_action"][t]), charge=_f(z["charge"][t]),
                   time=_f(z["time_steps"][t]), length=_f(z["length"][t]))  # fmt: skip
        collision = mx.array(task.contacts_from_sensors(sensordata[t]))
        _, parts = task.reward(x_pose, x1, ref1, mem, _f(z["action"][t]), _f(z["actuator_force"][t]), collision,
                               _f(z["limits"][t]), terms=True)  # fmt: skip
        for i, n in enumerate(names):
            ours[n].append(np.array(parts[n]) / task.dt)
            theirs[n].append(z["terms"][t][:, i])
        nxt = task.advance(mem, _f(z["action"][t]), _f(z["target"][t]), _f(z["c"][t]), _f(z["actuator_force"][t]),
                           _f(z["limits"][t]))  # fmt: skip
        np.testing.assert_allclose(np.array(nxt["charge"]), z["charge_after"][t], atol=1e-5)
        drops.append(np.array(task.terminated(x_pose, ref1)))
        ends.append(np.array(task.reference_end(mem)))
        unstable.append(task.unstable(z["qpos"][t], z["qvel"][t]))
    for n in names:
        a, b = np.concatenate(theirs[n]), np.concatenate(ours[n])
        assert n in EXACT + POSE, n
        np.testing.assert_allclose(b, a, atol=1e-3, rtol=1e-4, err_msg=n)
    assert np.concatenate(theirs["finger_collision"]).min() < 0  # the collision slots were exercised
    np.testing.assert_array_equal(np.stack(drops), z["term_object_position_error"] | z["term_object_orientation_error"])
    np.testing.assert_array_equal(np.stack(ends), z["term_reference_end"])
    np.testing.assert_array_equal(np.stack(unstable), z["term_unstable"])
    assert all(z[f"term_{k}"].any() for k in ("object_position_error", "object_orientation_error", "reference_end"))


def test_overcurrent_above_threshold_matches_upstream(setup):
    """Upstream's sustained_overcurrent called on charges across its 0.8 threshold (the released policy never charges a
    joint that far): the penalty's nonzero branch and the integrator, per-world limits included."""
    z, _, task, _, _, _ = setup
    n = z["oc_tau"].shape[1]
    x, eye = mx.zeros((n, 58)), mx.broadcast_to(mx.eye(3), (n, 3, 3))
    ref = dict(
        q=mx.zeros((n, 20)), p=mx.zeros((n, 3)), R=eye, links=mx.zeros((n, 21, 3))
    )  # the pose terms do not matter
    for k in range(z["oc_value"].shape[0]):
        mem = task.reset_memory(n)
        mem["charge"] = _f(z["oc_charge_in"][k])
        _, parts = task.reward(x, x, ref, mem, mx.zeros((n, 20)), _f(z["oc_tau"][k]), mx.zeros((n, 15)), _f(z["oc_limits"][k]),
                               terms=True)  # fmt: skip
        np.testing.assert_allclose(np.array(parts["overcurrent"]) / task.dt, z["oc_value"][k], atol=1e-3, rtol=1e-4)
        np.testing.assert_allclose(np.array(task.charge(mem, _f(z["oc_tau"][k]), _f(z["oc_limits"][k]))), z["oc_charge_out"][k],
                                   atol=1e-6)  # fmt: skip
    assert (z["oc_value"] < -1).all()


def test_stale_pose_is_the_last_substeps_start(setup):
    """What mjlab's terms read (wrist-local pen pose, link positions) is the kinematics of qpos_stale."""
    from supermimic_mlx.dex.sim import _quat_to_mat

    z, _, task, _, _, _ = setup
    for t in range(0, z["qpos"].shape[0], 10):
        x = _state(task, z["qpos_stale"][t], z["qvel_stale"][t], z["mocap_pos"][t], z["mocap_quat"][t])
        xn = np.array(x)
        np.testing.assert_allclose(xn[:, 40:43], z["pose_stale"][t][:, :3], atol=1e-5)
        np.testing.assert_allclose(xn[:, 43:52].reshape(-1, 3, 3), _quat_to_mat(z["pose_stale"][t][:, 3:]), atol=1e-5)
        np.testing.assert_allclose(np.array(task.links(x[:, :20])).reshape(-1, 63), z["links_stale"][t], atol=1e-5)


def test_observations_match_upstream(setup):
    """The critic observation exactly; the policy's command and last action exactly, its joint terms within their
    noise of the biased / scaled values (the camera term is the camera model's: test_dex_pen_task)."""
    z, _, task, _, _, ref = setup
    for t in range(z["obs_qpos"].shape[0]):
        x = _state(task, z["obs_qpos"][t], z["obs_qvel"][t], z["mocap_pos"][t], z["mocap_quat"][t])
        r = ref.lookup(_f(z["obs_time_steps"][t]), _f(z["obs_start"][t]), _f(z["obs_length"][t]))
        mem = task.reset_memory(x.shape[0])
        mem.update(a1=_f(z["obs_last_action"][t]), bias=_f(z["obs_bias"][t]))
        np.testing.assert_allclose(np.array(task.critic_obs(x, r, mem)), z["obs_critic"][t], atol=1e-4, err_msg=str(t))
        clean = np.array(task.actor_obs(x, r, mem, mx.zeros((x.shape[0], 6))))
        pol = z["obs_policy"][t]
        np.testing.assert_allclose(clean[:, :89], pol[:, :89], atol=1e-5)
        np.testing.assert_allclose(clean[:, 135:], pol[:, 135:], atol=1e-6)
        assert np.abs(clean[:, 89:109] - pol[:, 89:109]).max() <= 0.015 + 1e-5
        assert np.abs(clean[:, 109:129] - pol[:, 109:129]).max() <= 0.25 * 0.05 + 1e-5
