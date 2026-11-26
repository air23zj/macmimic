"""Per-term reward parity with upstream's mjlab: the port's task model, fed the inputs upstream's reward manager used
(a local dump of Wuji's WujiHand2_Reorient_50Hz with a released policy: data/third_party/ref_eval/reward_parity_dump.py),
reproduces every term. Orientation and tip slide differ slightly because mjlab reads body poses and site velocities
one physics substep stale; the port computes them from the post-step state (as Dex-Supermimic's own model does)."""

import os

import mlx.core as mx
import numpy as np
import pytest

from supermimic_mlx.dex import assets

DUMP = os.path.join(assets.DATA_DIR, "..", "third_party", "ref_eval", "results", "reward_parity_hand2.npz")
KEY = {"orientation_alignment": "orientation", "hand_pose": "hand_pose", "action_rate": "action_rate", "action_hf": "action_hf",
       "torque": "torque", "tip_slide": "tip_slide", "cage_escape": "cage", "finger_collision": "finger_collision",
       "hold_escalation": "hold", "palm_detach": "palm_detach"}  # fmt: skip
EXACT = {"hand_pose", "action_rate", "action_hf", "torque", "finger_collision", "hold_escalation", "palm_detach"}


@pytest.mark.skipif(not os.path.exists(DUMP), reason="local upstream dump not present")
def test_reward_terms_match_upstream():
    from supermimic_mlx.dex.mdp import ReorientTask
    from supermimic_mlx.dex.scene import build_model
    from supermimic_mlx.dex.sim import _quat_to_mat

    z = np.load(DUMP, allow_pickle=True)
    names = list(z["term_names"])
    m = build_model()
    task = ReorientTask(m)
    cq, cd = m.jnt_qposadr[m.joint("object/cube_freejoint").id], m.jnt_dofadr[m.joint("object/cube_freejoint").id]
    T, N = z["qpos"].shape[:2]
    ours, theirs = {n: [] for n in names}, {n: [] for n in names}
    for t in range(0, T, 4):
        qpos, qvel = z["qpos"][t], z["qvel"][t]
        pp, pR = z["mocap_pos"][t][:, 0], _quat_to_mat(z["mocap_quat"][t][:, 0])
        RpT = np.swapaxes(pR, -1, -2)
        Rc = RpT @ _quat_to_mat(qpos[:, cq + 3 : cq + 7])
        x = np.concatenate((qpos[:, task.qadr], qvel[:, task.dadr], np.einsum("nij,nj->ni", RpT, qpos[:, cq : cq + 3] - pp), Rc.reshape(N, 9),
                            np.einsum("nij,nj->ni", RpT, qvel[:, cd : cd + 3]), np.einsum("nij,nj->ni", Rc, qvel[:, cd + 3 : cd + 6])), -1)  # fmt: skip
        f = lambda k: mx.array(z[k][t].astype(np.float32))  # noqa: E731
        mem = dict(goal=mx.array((RpT @ _quat_to_mat(z["goal_quat"][t])).astype(np.float32)), hold=f("hold"), goal_timer=f("goal_timer"),
                   count=f("count"), in_window=f("in_window"), window_timer=f("window_timer"), reward_window_timer=f("reward_window_timer"),
                   reward_hold=f("reward_hold"), reward_hold_snapshot=f("reward_hold_snapshot"), within=f("within"), cage=f("cage"),
                   c1=f("hf_c1"), c2=f("hf_c2"), a1=f("prev_action"), a2=f("prev_prev_action"), age=f("hf_age"))  # fmt: skip
        aux = dict(palm_p=mx.array(pp.astype(np.float32)), palm_R=mx.array(pR.astype(np.float32)), pert_dir=mx.zeros((N, 3)),
                   pert_vel=mx.zeros((N, 6)), env_origin=mx.zeros((N, 3)), dr=mx.ones((N, 6)))  # fmt: skip
        _, _, parts = task.reward(mx.array(x.astype(np.float32)), mem, aux, f("action"), mx.array(task.contacts_from_sensors(z["sensordata"][t])),
                                  f("actuator_force"), terms=True, target=f("target"))  # fmt: skip
        for i, n in enumerate(names):
            ours[n].append(np.array(parts[KEY[n]]) / task.dt)
            theirs[n].append(z["terms"][t][:, i])
    for n in names:
        a, b = np.concatenate(theirs[n]), np.concatenate(ours[n])
        if n in EXACT:
            np.testing.assert_allclose(b, a, atol=1e-3, rtol=1e-4, err_msg=n)
        else:  # one physics substep of staleness upstream
            assert abs(a.mean() - b.mean()) < 0.05 * max(abs(a.mean()), 0.1) + 0.02, (n, a.mean(), b.mean())
            assert np.corrcoef(a, b)[0, 1] > 0.9, n
