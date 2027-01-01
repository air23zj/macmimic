"""Render a hand-reorientation policy under evaluation conditions: one world of the training task at the final
curriculum level (pushes and randomization on, as supermimic_mlx.dex.evaluate measures it), the Wuji hand and its
cube, plus the current goal orientation as a translucent cube beside the hand (it flashes green when a goal is
reached and the next one appears).

    uv run python tools/render_dex.py --ckpt logs/dex/macmimic25_s0/ckpt_002190 --seconds 20 --out hand.mp4
"""

import argparse
import subprocess

import mlx.core as mx
import mujoco
import numpy as np

from supermimic_mlx.dex import kinematics
from supermimic_mlx.dex.networks import load_actor_checkpoint
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.video import h264_args

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=None, help="a checkpoint of supermimic_mlx.dex.train")
p.add_argument("--upstream", default=None, help="or a released actor converted by tools/convert_dex_checkpoint.py")
p.add_argument("--task", default="hand2-reorient", choices=("hand1-reorient", "hand2-reorient"))
p.add_argument("--seed", type=int, default=0, help="the evaluation seed (randomization, goals, pushes)")
p.add_argument("--world", type=int, default=0, help="which of --worlds to film")
p.add_argument("--worlds", type=int, default=4)
p.add_argument("--seconds", type=float, default=20.0)
p.add_argument("--azimuth", type=float, default=200.0)
p.add_argument("--elevation", type=float, default=-45.0)
p.add_argument("--distance", type=float, default=0.40)
p.add_argument("--ghost_offset", type=float, default=0.11, help="the goal cube's distance from the hand's cube (m), across the view")
p.add_argument("--width", type=int, default=960)
p.add_argument("--height", type=int, default=720)
p.add_argument("--crf", type=int, default=20, help="x264 quality: lower = larger file; the site's videos use 26")
p.add_argument("--out", default="hand.mp4")
a = p.parse_args()

kinematics.set_analytic_vjp(True)
env = DexEnv(a.worlds, seed=a.seed, randomize=True, max_common_steps=20064, task=a.task)
env.events.curriculum.set_levels(success=1.0, adaptive=1.0, apply=True)
env.step_counter = 20064
task = env.task
if a.upstream:
    from supermimic_mlx.dex.networks import load_upstream_actor

    actor, _ = load_upstream_actor(a.upstream)
else:
    actor = load_actor_checkpoint(a.ckpt)
act = mx.compile(lambda h: actor(task.flatten_history(h)))

model = env.model  # visual fields only below: the physics does not read them
model.vis.global_.offwidth, model.vis.global_.offheight = max(a.width, 640), max(a.height, 480)
tag_body = model.body("robot/right_wrist_tag_frame").id if a.task == "hand2-reorient" else -1  # Hand 1: a site
for i in range(model.ngeom):  # hide the collision meshes (translucent purple), the calibration jig and the tag frame's axes
    name = model.geom(i).name
    if (model.geom_group[i] == 2 and name != "object/cube_visual") or name == "robot/jig_table_visual" or model.geom_bodyid[i] == tag_body:
        model.geom_rgba[i, 3] = 0.0
model.site_rgba[:, 3] = 0.0  # the wrist tag and the other sites
model.geom_rgba[model.geom("terrain").id] = (0.15, 0.16, 0.19, 1.0)  # a dark floor, as the project page's panels
model.vis.headlight.ambient[:] = 0.42
model.vis.headlight.diffuse[:] = 0.75
model.vis.headlight.specular[:] = 0.25
data = mujoco.MjData(model)
r = mujoco.Renderer(model, a.height, a.width)
cam = mujoco.MjvCamera()
cam.distance, cam.elevation, cam.azimuth = a.distance, a.elevation, a.azimuth
cube_body = model.body("object/cube").id
mat_id = model.material("object/arucocube").id
az = np.deg2rad(a.azimuth)
across = np.array([-np.sin(az), np.cos(az), 0.0])  # horizontal, perpendicular to the view
w = a.world
ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}",
                           "-r", "50", "-i", "-", "-pix_fmt", "yuv420p", *h264_args(a.crf), a.out], stdin=subprocess.PIPE)  # fmt: skip
goals = flash = 0
look = None
for t in range(int(a.seconds / task.dt)):
    count0 = int(np.array(env.mem["count"])[w])
    rec, info = env.step(act(env.obs_history()))
    if rec["done"][w]:
        look = None  # a new episode may tilt the hand: re-aim
    elif int(np.array(env.mem["count"])[w]) > count0:
        goals += 1
        flash = 25  # half a second of green
    data.qpos[:], data.qvel[:] = env.qpos[w], env.qvel[w]
    data.mocap_pos[:], data.mocap_quat[:] = env.mocap_pos[w], env.mocap_quat[w]
    mujoco.mj_forward(model, data)
    _, pR = env.palm_pose()
    cube = data.xpos[cube_body].copy()
    look = cube if look is None else 0.97 * look + 0.03 * cube  # a steady camera that follows a dropped cube slowly
    cam.lookat[:] = look + 0.5 * a.ghost_offset * across
    r.update_scene(data, cam)
    g = r.scene.geoms[r.scene.ngeom]
    R_goal = pR[w] @ np.array(env.mem["goal"][w])  # palm frame -> world
    rgba = np.array([0.55, 1.0, 0.55, 0.75] if flash > 0 else [1.0, 1.0, 1.0, 0.45], np.float32)
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.full(3, 0.027), look + a.ghost_offset * across + np.array([0, 0, 0.01]),
                        R_goal.astype(np.float64).flatten(), rgba)  # fmt: skip
    g.matid = mat_id
    r.scene.ngeom += 1
    flash = max(flash - 1, 0)
    ffmpeg.stdin.write(r.render().tobytes())
ffmpeg.stdin.close()
ffmpeg.wait()
print(f"wrote {a.out}: {a.seconds:.0f} s, world {w}, {goals} goals reached")
