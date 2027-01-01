"""Render a pen-spin policy: one world of the Hand 2 pen-spin task, the Wuji hand and its pen, plus the reference pen
(the clip's pen pose at the current clip time) as a translucent ghost. The ghost sits on the real pen while the policy
tracks well and drifts away when it does not. Modes are those of supermimic_mlx.dex.pen.sim: "play" (Dex-Supermimic's
play config: no randomization or disturbances, true pen pose) and "trained" (the training task at the checkpoint's
curriculum level, with the camera model and the randomization; pushes and freezes only above curriculum level 0, so
none at the default --common_step). The ghost uses the model's nominal pen geometry, so in "trained" mode, where each
world's pen length is randomized, its end boxes do not sit exactly on the real pen's.

    uv run python tools/render_pen.py --ckpt logs/dex/<run>/ckpt_008000 --mode play --seconds 20 --out pen.mp4
    uv run python tools/render_pen.py --upstream data/dex/upstream/model_hand2_pen_spin_8000_actor.npz --out pen.mp4
"""

import argparse
import subprocess

import mlx.core as mx
import mujoco
import numpy as np

from supermimic_mlx.dex.networks import load_actor_checkpoint, load_upstream_actor
from supermimic_mlx.dex.pen.sim import PenEnv
from supermimic_mlx.video import h264_args


def _mat3(quat):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, quat)
    return m.reshape(3, 3)


p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=None, help="a checkpoint of supermimic_mlx.dex.train")
p.add_argument("--upstream", default=None, help="or a released actor converted by tools/convert_dex_checkpoint.py")
p.add_argument("--mode", default="play", choices=("play", "trained"))
p.add_argument(
    "--common_step", type=int, default=20064,
    help="--mode trained: the run's per-world simulator step counter at the checkpoint (env.step_counter; in "
         "train_log.csv the third column is step_counter * num_envs); any value up to 40,000 (the curriculum's start) is level 0 (default; the release: 20,064)",
)
p.add_argument("--seed", type=int, default=0, help="the evaluation seed (start frames, randomization, pushes)")
p.add_argument("--world", type=int, default=0, help="which of --worlds to film")
p.add_argument("--worlds", type=int, default=4)
p.add_argument("--seconds", type=float, default=20.0)
p.add_argument("--azimuth", type=float, default=200.0)
p.add_argument("--elevation", type=float, default=-35.0)
p.add_argument("--distance", type=float, default=0.34)
p.add_argument("--ghost_alpha", type=float, default=0.40)
p.add_argument("--width", type=int, default=960)
p.add_argument("--height", type=int, default=720)
p.add_argument("--crf", type=int, default=20, help="x264 quality: lower = larger file; the site's videos use 26")
p.add_argument("--out", default="pen.mp4")
a = p.parse_args()
if not (a.ckpt or a.upstream):
    p.error("give --ckpt or --upstream")

env = PenEnv(a.worlds, seed=a.seed, mode=a.mode, max_common_steps=a.common_step)
actor = load_upstream_actor(a.upstream)[0] if a.upstream else load_actor_checkpoint(a.ckpt)
act = mx.compile(lambda o: actor(o))

model = env.model  # visual fields only below: the physics does not read them
model.vis.global_.offwidth, model.vis.global_.offheight = max(a.width, 640), max(a.height, 480)
pen_body = model.body("object/cube").id
pen_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == pen_body]
for i in range(model.ngeom):  # hide the collision meshes (group 2) of the hand, keep the pen
    if model.geom_group[i] == 2 and i not in pen_geoms:
        model.geom_rgba[i, 3] = 0.0
for i in pen_geoms:
    model.geom_group[i] = 0
model.site_rgba[:, 3] = 0.0
model.geom_rgba[model.geom("terrain").id] = (0.15, 0.16, 0.19, 1.0)  # a dark floor, as the project page's panels
model.vis.headlight.ambient[:] = 0.42
model.vis.headlight.diffuse[:] = 0.75
model.vis.headlight.specular[:] = 0.25
data = mujoco.MjData(model)
r = mujoco.Renderer(model, a.height, a.width)
cam = mujoco.MjvCamera()
cam.distance, cam.elevation, cam.azimuth = a.distance, a.elevation, a.azimuth
palm_p, palm_R = env.palm_p[0], env.palm_R[0]  # the fixed mount
geom_R = [_mat3(model.geom_quat[i] / np.linalg.norm(model.geom_quat[i])) for i in pen_geoms]
w = a.world
ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}",
                           "-r", "50", "-i", "-", "-pix_fmt", "yuv420p", *h264_args(a.crf), a.out], stdin=subprocess.PIPE)  # fmt: skip
look, errs, ends = None, [], 0
for t in range(int(a.seconds / env.task.dt)):
    rec, info = env.step(act(env.obs_history()))
    errs.append(info["pos_err"][w])
    if rec["done"][w]:
        ends += 1
        look = None  # a new episode: re-aim
    data.qpos[:], data.qvel[:] = env.qpos[w], env.qvel[w]
    mujoco.mj_forward(model, data)
    pen = data.xpos[pen_body].copy()
    look = pen if look is None else 0.97 * look + 0.03 * pen  # a steady camera that follows a dropped pen slowly
    cam.lookat[:] = look
    r.update_scene(data, cam)
    mem = env.mem  # the clip time the policy just got: the reference pen it tracks next
    ref = env.ref.lookup(mem["time"][w : w + 1], mem["start"][w : w + 1], mem["length"][w : w + 1])
    ref_p = palm_R @ np.array(ref["p"][0], np.float64) + palm_p  # palm frame -> world
    ref_R = palm_R @ np.array(ref["R"][0], np.float64)
    for gi, Rg in zip(pen_geoms, geom_R):
        if r.scene.ngeom >= r.scene.maxgeom:
            break
        g = r.scene.geoms[r.scene.ngeom]
        size = model.geom_size[gi].copy()
        gpos = ref_p + ref_R @ model.geom_pos[gi]
        mujoco.mjv_initGeom(g, int(model.geom_type[gi]), size, gpos, (ref_R @ Rg).flatten(), np.array([0.2, 0.9, 0.5, a.ghost_alpha], np.float32))  # fmt: skip
        r.scene.ngeom += 1
    ffmpeg.stdin.write(r.render().tobytes())
ffmpeg.stdin.close()
ffmpeg.wait()
print(
    f"wrote {a.out}: {a.seconds:.0f} s, world {w}, mean position error {100 * np.mean(errs):.2f} cm, {ends} episodes ended"
)
