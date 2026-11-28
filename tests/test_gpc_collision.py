"""Self-collision option of the G1 scene: off = the ground-only model, on = robot geoms collide with each other."""

import mujoco
import numpy as np
import pytest

from supermimic_mlx.robots import g1
from supermimic_mlx.scene import build_model
from supermimic_mlx.sim import TrackingSim


def _robot_robot_contacts(m, d) -> int:
    robot = {b for b in range(m.nbody) if m.body(b).name.startswith("robot/")}
    return sum(m.geom_bodyid[c.geom1] in robot and m.geom_bodyid[c.geom2] in robot for c in d.contact[: d.ncon])


def _forward(m, joints: dict[str, float] | None = None, z: float = g1.INIT_ROOT_POS[2]):
    d = mujoco.MjData(m)
    d.qpos[:3], d.qpos[3] = (0, 0, z), 1.0
    q = g1.default_joint_pos().astype(np.float64)
    for k, v in (joints or {}).items():
        q[g1.JOINT_NAMES.index(k)] = v
    d.qpos[7:] = q
    mujoco.mj_forward(m, d)
    return d


def test_off_is_the_ground_only_model():
    a, b = build_model(), build_model(self_collision=False)
    assert a.ngeom == b.ngeom
    assert (a.geom_contype == b.geom_contype).all() and (a.geom_conaffinity == b.geom_conaffinity).all()
    assert all(a.geom_contype[g] == 0 and a.geom_conaffinity[g] == 1 for g in range(1, a.ngeom))
    assert a.nexclude == 0


def test_on_robot_geoms_collide_with_all():
    m = build_model(self_collision=True)
    assert all(m.geom_contype[g] == 1 and m.geom_conaffinity[g] == 1 for g in range(1, m.ngeom))
    assert m.nexclude == len(g1.SELF_COLLISION_EXCLUDES)


def test_default_pose_has_no_self_contact_and_still_touches_ground():
    m = build_model(self_collision=True)
    d = _forward(m, z=0.7)
    assert _robot_robot_contacts(m, d) == 0
    assert d.ncon > 0  # the feet reach the ground


def test_crossed_legs_touch_only_with_self_collision():
    cross = {"left_hip_roll_joint": -0.5, "right_hip_roll_joint": 0.5, "left_hip_yaw_joint": -0.5,
             "right_hip_yaw_joint": 0.5}  # fmt: skip
    on = _robot_robot_contacts(build_model(self_collision=True), _forward(build_model(self_collision=True), cross))
    off_m = build_model()
    off = _robot_robot_contacts(off_m, _forward(off_m, cross))
    assert on > 0 and off == 0


def test_superdex_backend_refuses_self_collision():
    with pytest.raises(ValueError, match="self_collision"):
        TrackingSim(1, None, None, None, backend="superdex", self_collision=True)
