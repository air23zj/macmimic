"""Evaluation of hand-reorientation policies, as Dex-Supermimic's experiment evaluator measures them: the training task
(its randomization and terminations), curriculum at a fixed level (upstream: the final one, 1.0), fixed seeds,
deterministic actions; reports goals reached, drops, orientation error (mean, 95th percentile), progress toward the
goal and reward.

    python -m supermimic_mlx.dex.evaluate --upstream data/dex/upstream/model_hand2_reorient_8000_actor.npz
    python -m supermimic_mlx.dex.evaluate --task hand1-reorient --upstream data/dex/upstream/model_hand1_reorient_8000_actor.npz
    python -m supermimic_mlx.dex.evaluate --ckpt logs/dex/<run>/ckpt_008000   (the task from the run's args.json)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import mlx.core as mx
import numpy as np

from .mdp import angle


def evaluate(actor, num_envs: int = 64, steps: int = 3000, seed: int = 0, level: float | None = 1.0,
             randomize: bool = True, exact_com: bool = False, task: str = "hand2-reorient") -> dict:  # fmt: skip
    """Roll `actor` (obs history (N, 207) -> actions) out for `steps` control steps of `num_envs` worlds. level:
    the curriculum level for both curricula and the push ramp (None: as at the start of training)."""
    from .sim import DexEnv

    max_common = 20064
    env = DexEnv(num_envs, seed=seed, randomize=randomize, max_common_steps=max_common, exact_com=exact_com, task=task)
    if level is not None:
        env.events.curriculum.set_levels(success=level, adaptive=level, apply=True)
        env.step_counter = int(round(max_common * level))
    task = env.task
    act = mx.compile(lambda h: actor(task.flatten_history(h)))
    angles, gains, rewards = [], [], []
    goals = drops = ended = 0
    t0 = time.time()
    for _ in range(steps):
        goal = env.mem["goal"]
        x0 = mx.array(env.state())
        before = angle(x0[:, 43:52].reshape(-1, 3, 3), goal)
        count0 = np.array(env.mem["count"])
        rec, info = env.step(act(env.obs_history()))
        R1 = mx.array(rec["x1"][:, 43:52].reshape(-1, 3, 3))
        after = np.array(angle(R1, goal))
        angles.append(after), gains.append(np.array(before) - after), rewards.append(rec["reward"])
        count1 = np.array(env.mem["count"])
        reset = rec["done"]
        goals += int(np.where(reset, 0, count1 - count0).sum())
        if "episode_goals" in info:
            goals += int((info["episode_goals"] - count0[reset]).sum())
            drops += int(info["drops"].sum())
            ended += info["ended"]
    a = np.concatenate(angles)
    minutes = num_envs * steps * task.dt / 60
    return dict(task=env.task_name, seed=seed, level=level, worlds=num_envs, steps=steps, transitions=num_envs * steps, goals_reached=goals,
                goals_per_world_minute=goals / minutes, drops=drops, drops_per_world_minute=drops / minutes, episodes_ended=ended,
                angle_rad_mean=float(a.mean()), angle_rad_p95=float(np.quantile(a, 0.95)),
                target_progress_rad_mean=float(np.concatenate(gains).mean()), reward_mean=float(np.concatenate(rewards).mean()),
                seconds=time.time() - t0)  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", type=str, default=None, help="a released actor converted by tools/convert_dex_checkpoint.py")
    p.add_argument("--ckpt", type=str, default=None, help="a checkpoint of supermimic_mlx.dex.train")
    p.add_argument("--random", action="store_true", help="a uniform random policy, for scale")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--level", type=float, default=1.0)
    p.add_argument("--exact_com", action="store_true")
    p.add_argument("--task", default=None, choices=("hand1-reorient", "hand2-reorient"),
                   help="default: a checkpoint's run task (its args.json), else hand2-reorient")
    a = p.parse_args()
    task = a.task
    if task is None and a.ckpt:
        run_args = os.path.join(os.path.dirname(a.ckpt.rstrip("/")), "args.json")
        task = json.load(open(run_args)).get("task") if os.path.exists(run_args) else None
    task = task or "hand2-reorient"
    if task == "hand2-pen-spin":
        p.error("a pen-spin run: use python -m supermimic_mlx.dex.pen.evaluate")
    if a.upstream:
        from .networks import load_upstream_actor

        actor, _ = load_upstream_actor(a.upstream)
    elif a.ckpt:
        from .networks import load_actor_checkpoint

        actor = load_actor_checkpoint(a.ckpt)
    else:
        rng = np.random.default_rng(0)
        actor = lambda o: mx.array(rng.uniform(-1, 1, (o.shape[0], 20)).astype(np.float32))  # noqa: E731
    for s in a.seeds:
        print(json.dumps(evaluate(actor, a.envs, a.steps, s, a.level, exact_com=a.exact_com, task=task)), flush=True)


if __name__ == "__main__":
    main()
