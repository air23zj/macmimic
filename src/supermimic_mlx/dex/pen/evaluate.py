"""Evaluation of pen-spin policies in the protocol of upstream's pen evaluation (data/third_party/ref_eval/pen_eval.py,
which drives Dex-Supermimic's pen task): 64 worlds, fixed seeds, deterministic actions, the training task at a fixed
curriculum level ("trained": the checkpoint's, "final": 1.0) or Dex-Supermimic's play config ("play"). Reports clips
completed (reference_end) and drops (the other terminations) per world-minute, the completed share goals / (goals +
drops), the pen's position and shaft-direction errors (upstream's tracking metrics: every world, every step, on the
pose the terminations read) and the reward per step.

    python -m supermimic_mlx.dex.pen.evaluate --upstream data/dex/upstream/model_hand2_pen_spin_8000_actor.npz \
        --mode trained final play --seeds 0 1
    python -m supermimic_mlx.dex.pen.evaluate --ckpt logs/dex/<run>/ckpt_008000 --common_step <the run's steps>
"""

from __future__ import annotations

import argparse
import json
import math
import time

import mlx.core as mx
import numpy as np


def evaluate_pen(actor, num_envs: int = 64, steps: int = 2000, seed: int = 0, mode: str = "trained",
                 recipe: str = "03", common_step: int = 20064) -> dict:  # fmt: skip
    """Roll `actor` (observation (N, 155) -> actions) out for `steps` control steps of `num_envs` worlds in `mode`
    (pen.sim.MODES); common_step: the checkpoint's common step counter ("trained" evaluates at its level)."""
    from .sim import PenEnv

    env = PenEnv(num_envs, seed=seed, mode=mode, recipe=recipe, max_common_steps=common_step)
    act = mx.compile(lambda o: actor(o))
    rewards, pos, shaft = [], [], []
    goals = drops = ended = unstable = 0
    t0 = time.time()
    for _ in range(steps):
        rec, info = env.step(act(env.obs_history()))
        rewards.append(rec["reward"]), pos.append(info["pos_err"]), shaft.append(info["shaft_err"])
        unstable += info["unstable"]
        if info["ended"]:
            goals += int(info["episode_goals"].sum())
            drops += int(info["drops"].sum())
            ended += info["ended"]
    minutes = num_envs * steps * env.task.dt / 60
    return dict(task=env.task_name, mode=mode, seed=seed, level=env.level, worlds=num_envs, steps=steps,
                transitions=num_envs * steps, goals_reached=goals, goals_per_world_minute=goals / minutes, drops=drops,
                drops_per_world_minute=drops / minutes, completed_frac=goals / max(goals + drops, 1),
                episodes_ended=ended, unstable=unstable, pos_err_cm=100 * float(np.nanmean(np.concatenate(pos))),
                shaft_err_deg=math.degrees(float(np.nanmean(np.concatenate(shaft)))),
                reward_mean=float(np.nanmean(np.concatenate(rewards))), seconds=time.time() - t0)  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--upstream", type=str, default=None, help="a released actor converted by tools/convert_dex_checkpoint.py"
    )
    p.add_argument("--ckpt", type=str, default=None, help="a checkpoint of supermimic_mlx.dex.train")
    p.add_argument("--mode", nargs="+", default=["trained"], choices=("train", "trained", "final", "play"))
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--recipe", default="03")
    p.add_argument(
        "--common_step",
        type=int,
        default=20064,
        help="--mode trained: the run's per-world simulator step counter at the checkpoint (env.step_counter; in "
        "train_log.csv the third column is step_counter * num_envs); any value up to 40,000 (the curriculum's start) is "
        "level 0 (the default; the release: 20,064)",
    )
    a = p.parse_args()
    if a.upstream:
        from ..networks import load_upstream_actor

        actor, _ = load_upstream_actor(a.upstream)
    elif a.ckpt:
        from ..networks import load_actor_checkpoint

        actor = load_actor_checkpoint(a.ckpt)
    else:
        p.error("give --upstream or --ckpt")
    for mode in a.mode:
        for s in a.seeds:
            print(json.dumps(evaluate_pen(actor, a.envs, a.steps, s, mode, a.recipe, a.common_step)), flush=True)


if __name__ == "__main__":
    main()
