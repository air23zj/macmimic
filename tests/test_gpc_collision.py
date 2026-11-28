"""Self-collision option of the G1 scene: off = the ground-only model, on = the left leg's geoms collide with the
right leg's (nothing else does)."""

import copy
import glob
import os

import mujoco
import numpy as np
import pytest

from supermimic_mlx.robots import g1
from supermimic_mlx.scene import Index, build_model
from supermimic_mlx.sim import TrackingSim


def _robot_robot_contacts(m, d, ix, only_penetrating: bool = False) -> int:
    robot = set(ix.robot_geoms.tolist())
    return sum(
        c.geom1 in robot and c.geom2 in robot and (c.dist < 0 or not only_penetrating) for c in d.contact[: d.ncon]
    )


def _pose(m, joints: dict[str, float] | None = None, z: float = g1.INIT_ROOT_POS[2]):
    d = mujoco.MjData(m)
    d.qpos[:3], d.qpos[3] = (0, 0, z), 1.0
    q = g1.default_joint_pos().astype(np.float64)
    for k, v in (joints or {}).items():
        q[g1.JOINT_NAMES.index(k)] = v
    d.qpos[7:] = q
    mujoco.mj_forward(m, d)
    return d


M_ON, M_OFF = build_model(self_collision=True), build_model()
IX_ON, IX_OFF = Index(M_ON), Index(M_OFF)


def test_off_is_the_ground_only_model():
    a, b = M_OFF, build_model(self_collision=False)
    assert a.ngeom == b.ngeom
    assert (a.geom_contype == b.geom_contype).all() and (a.geom_conaffinity == b.geom_conaffinity).all()
    assert all(a.geom_contype[g] == 0 and a.geom_conaffinity[g] == 1 for g in IX_OFF.robot_geoms)
    assert a.nexclude == 0


def test_on_only_the_legs_collide_with_each_other():
    m = M_ON
    assert all(m.geom_contype[g] == 1 and m.geom_conaffinity[g] == 1 for g in IX_ON.ground_geoms)
    for g in IX_ON.robot_geoms:
        body = m.body(m.geom_bodyid[g]).name.replace("robot/", "")
        if body in g1.LEG_BODIES:
            want = (2, 5) if body.startswith("left") else (4, 3)
        else:
            want = (0, 1)
        assert (m.geom_contype[g], m.geom_conaffinity[g]) == want, body


def test_default_pose_has_no_self_contact_and_still_touches_ground():
    d = _pose(M_ON, z=0.7)
    assert _robot_robot_contacts(M_ON, d, IX_ON) == 0
    assert d.ncon > 0  # the feet reach the ground


def test_crossed_legs_touch_only_with_self_collision():
    cross = {"left_hip_roll_joint": -0.5, "right_hip_roll_joint": 0.5, "left_hip_yaw_joint": -0.5,
             "right_hip_yaw_joint": 0.5}  # fmt: skip
    assert _robot_robot_contacts(M_ON, _pose(M_ON, cross), IX_ON) > 0
    assert _robot_robot_contacts(M_OFF, _pose(M_OFF, cross), IX_OFF) == 0


def test_arm_in_torso_does_not_collide():
    arm = {"left_shoulder_roll_joint": -1.2, "left_elbow_joint": 1.0}  # the forearm swings into the torso hull
    assert _robot_robot_contacts(M_ON, _pose(M_ON, arm), IX_ON) == 0
    everything = copy.deepcopy(M_ON)  # counterfactual: every robot geom collides with every other
    everything.geom_contype[IX_ON.robot_geoms] = everything.geom_conaffinity[IX_ON.robot_geoms] = 1
    everything.body_contype[:] = everything.body_conaffinity[:] = 1  # MuJoCo's body-level pre-filter
    assert _robot_robot_contacts(everything, _pose(everything, arm), IX_ON, only_penetrating=True) > 0


def test_superdex_backend_refuses_self_collision():
    with pytest.raises(ValueError, match="self_collision"):
        TrackingSim(1, None, None, None, backend="superdex", self_collision=True)


@pytest.mark.skipif(not glob.glob(os.path.join(g1.MOTION_DIR, "*.csv")), reason="needs data/lafan1_g1")
def test_references_rarely_self_penetrate():
    d = mujoco.MjData(M_ON)
    n = hits = 0
    for f in sorted(glob.glob(os.path.join(g1.MOTION_DIR, "*.csv"))):
        p, quat, j, _ = g1.load_motion(f)
        for t in range(0, len(p), 3):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:36] = p[t], quat[t], j[t]
            mujoco.mj_forward(M_ON, d)
            n += 1
            hits += _robot_robot_contacts(M_ON, d, IX_ON, only_penetrating=True) > 0
    print(f"{hits} of {n} reference frames self-penetrate ({100 * hits / n:.2f} %)")
    assert hits / n < 0.01
