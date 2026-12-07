"""Training of the Wuji hand tasks on Apple silicon (the hand SuperMimic variant, MLX): cube reorientation (Hand 1,
Hand 2), the Hand 2 pen spin (--task hand2-pen-spin, its pen_* presets) and DexGO's grasp transitions (--task dexgo,
arXiv 2611.36195; its dexgo_* presets).

    python -m supermimic_mlx.dex.train --preset dexsupermimic --log_dir logs/dex/dsm_s0 --seed 0
    python -m supermimic_mlx.dex.train --preset macmimic --log_dir logs/dex/mm_s0 --seed 0
    python -m supermimic_mlx.dex.train --task hand2-pen-spin --preset pen_dexsupermimic --log_dir logs/dex/pen_dsm_s0
    python -m supermimic_mlx.dex.train --task dexgo --log_dir logs/dexgo/run --max_hours 24

Presets:
- dexsupermimic: Dex-Supermimic's recipe (its code defaults and the released checkpoints' stored configs): 1024
  worlds, 0.4 updates per simulator step, world model 3 x 2048 with 10 updates of 2048 8-step windows per iteration
  (25 % near failures), policy from iteration 500 on 1024 x 32 imagined steps, learned termination from 800,
  critic 5 x 4, Adam at 2e-4 with a cosine decay over 250,000 iterations, 8,000 iterations.
- macmimic: MacMimic's techniques that carry over to the hand (docs/superpowers/specs/2026-11-20-dex-supermimic-port-
  design.md, section 6): world model 3 x 1024 with Muon at 8x the step size and 3 updates per iteration (the policy
  keeps upstream's Adam), no world-model-only warm-up, bf16 LayerNorm, and a policy batch of 4,096 imagined starts
  (one batch of 1,024 gives a gradient that is mostly noise; 4x the batch costs 2.1x the iteration time).
- pen_dexsupermimic / pen_macmimic: the pen spin (supermimic_mlx.dex.pen: PenEnv, PenLearner) with Dex-Supermimic's
  pen recipe, or with macmimic30's levers that carry over (see PRESETS). The reorient-only options (the cube's
  world-model inputs and symmetry, goals, COM, cage logic, release layout, staggered starts) are errors there.
- dexgo_macmimic: DexGO (supermimic_mlx.dex.dexgo: DexGoTaskEnv, DexGoLearner) on the grasp library's training objects
  (--grasp_library DIR: DIR/train; --num_objects N: the first N objects with grasps, 0 all), pen_macmimic's recipe as
  the starting point with collection noise 0.1 (see PRESETS). The reorient-only options and the pen's are errors there.
  A DexGO run needs a new or empty --log_dir; `--init_from DIR --init_parts all` resumes the run in DIR (its learner,
  optimizers, curriculum, iteration count and training clock; resume_dexgo), e.g. after a crash:
      python -m supermimic_mlx.dex.train --task dexgo --log_dir logs/dexgo/run --max_hours 24 \\
          --init_from logs/dexgo/run --init_parts all
  --goal_kernel_wide W (off by default) adds a wide goal kernel to the paper's in the simulator's and imagination's
  reward (ruling P3-h, a deviation from the paper); a resumed run may switch it on or change it. --wrist_track
  {snap,ramp,ramp2..ramp5,soft} sets how the wrist follows its commanded step within a control step (rulings P3-m,
  P3-n; the preset's default is ramp2, snap is the earlier near-rigid weld); a resumed run keeps its checkpoint's unless
  it is given. --torque_weight W (default 0.01, the paper's) sets the reward's torque term's weight, in both rewards
  (ruling P3-t); a resumed run keeps its checkpoint's unless it is given. --drop_penalty R (default -30, the paper's;
  <= 0) sets the reward of a drop, in both rewards (ruling P3-u); a resumed run keeps its checkpoint's unless it is
  given.
  Ruling P3-i: train_log.csv's last columns are the logged iteration's policy-update diagnostics (DexGoLearner's
  PI_DIAGNOSTICS) and the tasks whose curriculum level changed since the previous line; --keep_full_states keeps the
  full state at every checkpoint (state_NNNNNN.*), and a replay resumes from one into a new directory:
      ... --log_dir logs/dexgo/replay --init_from logs/dexgo/run/state_004500 --init_parts all
Every preset value can be overridden by its flag. Checkpoints are evaluated as they are written (supermimic_mlx.dex.
evaluate, 64 worlds; the pen: supermimic_mlx.dex.pen.evaluate in "trained" mode at the run's curriculum) and pruned like
the humanoid runs' (newest, best, not yet evaluated). DexGO's are kept, all of them, and evaluated after the run
(supermimic_mlx.dex.dexgo.evaluate; its headline is the training wall time stored with each checkpoint).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from .. import hw, networks
from ..checkpoint import load_tree, prune_checkpoints, save_tree
from ..optim import flat, unflat
from . import kinematics
from .buffer import DexReplay
from .dexgo.env import WRIST_TRACKS
from .learner import AUX_DIM, MEM_DIM, Learner, LearnerCfg, cosine_lr, cube_rotations
from .networks import Actor

PEN_TASK = "hand2-pen-spin"
DEXGO_TASK = "dexgo"
# the reorient tasks' options at their neutral values (the cube's world-model inputs and symmetry, imagined goals, its
# exact COM, the release layout, the hard cage logic, staggered first episodes): any other value is an error for the pen
REORIENT_ONLY = dict(wm_cube_sym=False, imag_goal_frac=0.0, wm_gravity=False, wm_hand_geom=False,
                     wm_geom_reuse_fk=False, wm_hand_sdf=False, wm_hand_vel=False, wm_kin_prior=False, wm_geom_sg=False,
                     stagger_starts=False, exact_com=False, release_layout=False, hard_task=False)  # fmt: skip
PRESETS = {
    "dexsupermimic": dict(),
    # the policy stays on upstream's Adam at 2e-4: Muon at the same step size moves weights ~5x less (its update is
    # scaled to 0.2 x lr RMS), and a 45-min probe with it learned to hold the cube but barely to turn it (2026-11-21)
    # a policy batch of 4,096: 16.0 / 15.8 goals and 1.4 / 1.5 drops per world-minute in 2.9 h (release 13.6 / 14.0 and
    # 1.7 / 2.5); at 1,024 the same recipe reached 8.0 / 8.5 goals (2026-11-23)
    # (it was measured with the termination head's true branch on the next memory, a deviation from upstream found later)
    "macmimic": dict(wm_hidden="1024,1024,1024", wm_batches=3, wm_lr_mult=8.0, wm_opt="muon", wm_only_iters=0, ln_bf16=True,
                     pi_batch=4096, head_true_memory="next"),
    # the 30-minute recipe (docs/dex_hillclimb.md, 2026-11-25): 2,048 starts x 6 world-model updates, collection noise
    # 0.5, the cube's 24-fold symmetry as augmentation, the hand's points + their signed distances in the cube's frame
    # as world-model inputs, a 768-wide world model (1.24 it/s solo on the M4 Pro: ~2,230 iterations in 30 minutes),
    # a 4x actor step with a policy average, the learner overlapped with collection
    "macmimic30": dict(wm_hidden="768,768,768", wm_batches=6, wm_lr_mult=8.0, wm_opt="muon", wm_only_iters=0, ln_bf16=True,
                       pi_batch=2048, head_true_memory="next", action_noise=0.5, wm_cube_sym=True, wm_hand_geom=True,
                       wm_hand_sdf=True, pi_lr_mult=4.0, overlap=True, critic_rows=8192, pi_ema=0.99, precision="bf16"),
}
# the 25-minute recipe (docs/dex_hillclimb.md, 2026-11-26): macmimic30 with the first episodes' ends spread over the
# episode length (no wave of simultaneous timeouts at the takeoff) and the hand kinematics as one Metal kernel with
# a closed-form gradient (the same values; 1.46 it/s solo on the M4 Pro: ~2,190 iterations in 25 minutes)
PRESETS["macmimic25"] = dict(PRESETS["macmimic30"], stagger_starts=True, fk_grad="analytic")
# the pen spin (docs/superpowers/specs/2026-11-26-pen-spin-spec.md). Dex-Supermimic's pen recipe: its reorient
# hyperparameters (the parser's defaults: world model 3 x 2048, utd 0.4, horizon 32, 1,024 starts, Adam everywhere, the
# termination head from iteration 500 + 300) on 2,048 worlds (41 M transitions in 8,000 iterations), with imagination's
# joint-velocity noise 4x the simulator's as theirs; checkpoints evaluated on the upstream protocol's 2,000 steps
# and its precision layout (--precision mixed) and imagination starts from the held-out worlds too
PRESETS["pen_dexsupermimic"] = dict(task=PEN_TASK, num_envs=2048, imag_vel_noise_4x=True, eval_steps=2000, precision="mixed",
                                    imag_starts_holdout=True)  # fmt: skip
# macmimic30's levers that carry over to the pen (with macmimic25's kinematics kernel; not the cube's symmetry, its
# hand-in-cube world-model inputs or the staggered first episodes) on 1,024 worlds (a 3.05 GB replay); the simulator's
# velocity noise; the termination head from iteration 800 as upstream's (no world-model-only phase here)
PRESETS["pen_macmimic"] = dict(task=PEN_TASK, num_envs=1024, wm_hidden="768,768,768", wm_batches=6, wm_lr_mult=8.0,
                               wm_opt="muon", wm_only_iters=0, ln_bf16=True, pi_batch=2048, head_true_memory="next",
                               action_noise=0.5, pi_lr_mult=4.0, overlap=True, critic_rows=8192, pi_ema=0.99,
                               precision="bf16", fk_grad="analytic", failure_warmup_iters=800, eval_steps=2000)  # fmt: skip
# the pen spin's late anneal (the hill-climb's finding): pen_macmimic for 12,000 iterations, the actor's step multiplier
# falling 4 -> 1 and the collection noise 0.5 -> 0.1 (both linear) over the last 4,000, which brings the trained-mode drops
# from ~3 to under 1 per world-minute
PRESETS["pen_macmimic12k"] = dict(PRESETS["pen_macmimic"], iterations=12000, pi_lr_end_mult=1.0, pi_lr_decay_from=8000,
                                  pi_lr_decay_to=12000, action_noise_end=0.1, action_noise_decay_from=8000,
                                  action_noise_decay_to=12000)  # fmt: skip
# DexGO's grasp transitions (arXiv 2611.36195): pen_macmimic's recipe on DexGO's task, the starting point Phase 3 tunes,
# with collection noise 0.1 (ruling C1-a), not the pen's 0.5. The pen's actions are filtered absolute targets, where
# white noise mostly averages out; DexGO's are increments (the wrist target re-anchored on the measured pose every step,
# the finger commands integrated), so the noise is a random walk the policy has to cancel: at 0.5 it moves the wrist
# ~1.5 cm per axis per step, the per-step chance of E_t < 1 falls ~18x against noise 0, and 5 consecutive steps at
# widths <= 1.4 become all but impossible (tasks would stall near width 2; combinations never unlock); 0.1 keeps ~80 %
# of the noise-free per-step pass rate at width 1. The termination head's true branch always takes the next memory there
# (DexGoLearner sets head_true_memory="next" whatever --head_true_memory says; the preset's value already is "next").
# Per-start action-gradient clip 3 (ruling P3-k): unclipped, 1-2 of 2,048 imagined starts (fast object spin / in-hand
# slip, their gradient exploding back through the world model ~0.15-0.2 decades per step) set each batch's direction
# (pairwise cosine 0.12) and runs of such steps at the constant actor step crashed the policy (5 collapses in
# 7,000-12,530 iterations); clipped, batches agree (cosine 0.99) and a replay from 4.99 h had 0 collapses, 3.8x the
# completed goals and learned grasp change
# The wrist ramps to its commanded step over the first 2 of the 6 physics steps, then holds (rulings P3-m, P3-n;
# --wrist_track ramp2): snap's jump pulled the wrist there at ~195-335 m/s^2 and the held object slipped 5-37 mm per
# step (88 % of the 24 h policy's same-type failures were drops); the full 6-step ramp and the soft weld cut drops but
# left the wrist moving at each step's end, and the snap-trained policy timed out ~25 points more. ramp2 lands each
# step: untrained, the 24 h policy keeps its success (same-type 78.6 -> 79.5 %, grasp change 65.8 -> 71.6 %) with fewer
# drops (18.3 -> 16.2 %, 30.3 -> 23.9 %): docs/dexgo_hillclimb.md, "Wrist tracking". snap stays selectable.
# The wrist's translation step is 1.5 cm per control step at |a_p| = 1, half the paper's 3 cm (ruling P3-p, a recorded
# deviation): drops are 80 % of the trained policy's failures and halving the translation output halves them on two
# different trained policies (18.3 -> 7.3 %, 16.1 -> 8.1 %). The parser's default stays the paper's 0.03.
PRESETS["dexgo_macmimic"] = dict(PRESETS["pen_macmimic"], task=DEXGO_TASK, action_noise=0.1, act_grad_clip=3.0,
                                 wrist_track="ramp2", wrist_pos_step=0.015)  # fmt: skip
# each task's preset when --task is given without --preset
TASK_PRESETS = {PEN_TASK: "pen_dexsupermimic", DEXGO_TASK: "dexgo_macmimic"}


def parse(argv=None):
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--preset", default="dexsupermimic", choices=sorted(PRESETS))
    a("--task", default="hand2-reorient", choices=("hand1-reorient", "hand2-reorient", PEN_TASK, DEXGO_TASK))
    a("--recipe", default="03", help=f"--task {PEN_TASK}: the clip recipe (data/dex/pen_spin; 03: continuous "
      "multi-axis, the release's)")
    a("--imag_vel_noise_4x", action="store_true", help=f"--task {PEN_TASK}: imagination's joint-velocity noise 4x the "
      "simulator's (Dex-Supermimic's discrepancy, LearnerCfg.imag_vel_noise_4x)")
    a("--grasp_library", default="data/dexgo/grasps", help=f"--task {DEXGO_TASK}: the grasp library's directory (its "
      "train/ split is the training library, loaded identity-checked against the training objects)")
    a("--num_objects", type=int, default=0, help=f"--task {DEXGO_TASK}: train on the first N training objects that have "
      "grasps (0: all of them)")
    a("--log_dir", default="logs/dex/run")
    a("--seed", type=int, default=0)
    a("--num_envs", type=int, default=1024)
    a("--iterations", type=int, default=8000)
    a("--max_hours", type=float, default=None)
    a("--init_from", default=None, help="a run's last.* (or any full learner checkpoint; a run directory means its "
      "last.*): start --init_parts from it (diagnostic: e.g. a finished run's world model under a policy trained from "
      "scratch)")
    a("--init_parts", default="wm,fail", help="with --init_from (an error without it): comma-separated parts among pi, "
      f"wm, fail, critic (--task {DEXGO_TASK} also curriculum: the checkpoint's curriculum state, its meta's; or all "
      "alone: resume the run, see resume_dexgo)")
    a("--stop_after", type=int, default=None, help="stop (with a checkpoint) after this many iterations (counted from 0, "
      "also in a resumed run); the schedules still follow --iterations, so a short run tracks the start of a full one")
    a("--buffer_steps", type=int, default=1000)
    a("--warmup_steps", type=int, default=64)
    a("--utd", type=float, default=0.4)
    a("--wm_hidden", default="2048,2048,2048")
    a("--wm_batches", type=int, default=10)
    a("--wm_batch", type=int, default=2048)
    a("--wm_window", type=int, default=8)
    a("--wm_failure_frac", type=float, default=0.25)
    a("--wm_failure_horizon", type=int, default=16)
    a("--wm_only_iters", type=int, default=500)
    a("--failure_warmup_iters", type=int, default=300)
    a("--wm_lr_mult", type=float, default=1.0)
    a("--pi_lr_mult", type=float, default=1.0)
    a("--critic_lr_mult", type=float, default=1.0)
    a("--pi_lr_end_mult", type=float, default=None, help="the actor's step multiplier falls linearly from --pi_lr_mult to "
      "this between --pi_lr_decay_from and --pi_lr_decay_to (the world model, head and critic keep theirs; default: no schedule)")
    a("--pi_lr_decay_from", type=int, default=0)
    a("--pi_lr_decay_to", type=int, default=1)
    a("--imag_obs_noise", default="full", choices=["full", "no_outliers", "off"], help="the policy observation's "
      "corruption in imagination: all of it (upstream), without the 2 %% cube outliers, or none (the simulator keeps all)")
    a("--pi_batch", type=int, default=1024)
    a("--fk_grad", default="autodiff", choices=["autodiff", "analytic"], help="the hand kinematics' gradient: autodiff "
      "through the level recursion, or its closed form (the same values to float rounding, far fewer kernels)")
    a("--imag_goal_frac", type=float, default=0.0, help="this fraction of the imagined starts gets a new goal within "
      "--imag_goal_max rad of the cube's orientation (success timers cleared; the world model never sees the goal)")
    a("--imag_goal_max", type=float, default=1.0)
    a("--pi_steps", type=int, default=1, help="policy + critic updates per iteration, each on fresh imagined starts")
    a("--failure_clip", type=float, default=0.1, help="cap on the termination head's probability in imagination "
      "(Dex-Supermimic: 0.1); higher = imagined failures cost more")
    a("--act_grad_clip", type=float, default=0.0, help="clip each start's gradient at its action, per imagined step, to "
      "this many times the batch median (0: off, upstream)")
    a("--horizon", type=int, default=32)
    a("--pi_lam", type=float, default=1.0, help="the actor's objective: 1 = the horizon's return + its end value "
      "(upstream); < 1 = the critic's lambda-return with this lambda (the value enters at every imagined step)")
    a("--critic_epochs", type=int, default=5)
    a("--critic_minibatches", type=int, default=4)
    a("--critic_rows", type=int, default=0, help="rows per critic minibatch (0: horizon x pi_batch / critic_minibatches)")
    a("--lr", type=float, default=2e-4)
    a("--lr_decay_iters", type=int, default=250_000)
    a("--lr_final_ratio", type=float, default=0.03)
    a("--action_noise", type=float, default=0.1)
    a("--action_noise_spread", type=float, default=0.0, help="each training world's action noise is --action_noise times "
      "a fixed factor spaced evenly over [1 - s, 1 + s] (shuffled over the worlds; mean unchanged); 0 = one level")
    a("--action_noise_rho", type=float, default=0.0, help="the collection noise as an AR(1) process per world and joint "
      "with this lag-1 correlation (stationary std unchanged; 0 = white noise, the same draws as without the flag)")
    a("--action_noise_end", type=float, default=None, help="the collection noise falls linearly from --action_noise to this by "
      "--action_noise_decay_to, starting at --action_noise_decay_from (constant before it; default: constant)")
    a("--action_noise_decay_from", type=int, default=0, help="the iteration the --action_noise_end decay starts at (see "
      "--action_noise_end; default: 0)")
    a("--action_noise_decay_to", type=int, default=1)
    a("--wrist_noise_mult", type=float, default=1.0, help=f"--task {DEXGO_TASK}: the wrist's six action columns (a_p, a_r) "
      "get this times the collection noise (--action_noise and its schedule), the 20 finger columns the noise itself "
      "(default 1: one level for all 26)")
    a("--goal_kernel_wide", type=float, default=0.0, help=f"--task {DEXGO_TASK}: W > 0 makes the reward's goal term the "
      "mean of the paper's kernel exp(-E^2 / 2 sigma^2) and a wide one exp(-E^2 / 2 W^2), in the simulator's and "
      "imagination's reward alike (ruling P3-h, a deviation from the paper: at the curriculum's narrow widths the "
      "paper's kernel leaves the analytic-gradient actor no slope away from the goal); the curriculum's success test "
      "and the evaluation are unchanged. 0: off, the paper's reward. A resumed run (--init_parts all) may change it")
    a("--wrist_track", default="snap", choices=WRIST_TRACKS, help=f"--task {DEXGO_TASK}: how the wrist follows its "
      "commanded target (the measured pose + 3 cm / 0.06 rad x the action) within the 50 ms control step: snap, the "
      "stiff weld (~45 %% in the first physics step); ramp, the target moved linearly over the 6 physics steps; rampK "
      "(K = 2..5), that ramp over the first K physics steps, then held (ruling P3-n); soft, a weld of time constant ~ "
      "the control period (ruling P3-m, dexgo.env). The parser's default is snap, the DexGO preset's is its own "
      "(ramp2); a resumed run (--init_parts all) keeps its checkpoint's unless the flag is given")
    a("--wrist_pos_step", type=float, default=0.03, help=f"--task {DEXGO_TASK}: the wrist's translation, metres per "
      "control step at |a_p| = 1 (0 < step <= 0.05); 0.03 the paper's; the DexGO preset's 0.015 (ruling P3-p: drops "
      "halve, a recorded deviation). A resumed run (--init_parts all) keeps its checkpoint's unless the flag is given")
    a("--torque_weight", type=float, default=0.01, help=f"--task {DEXGO_TASK}: the weight of the reward's torque term "
      "-w ||tau||^2, in the simulator's and imagination's reward alike (finite, >= 0); 0.01 the paper's (ruling P3-t: "
      "a lower one lets the policy hold its grip harder, a recorded deviation). A resumed run (--init_parts all) "
      "keeps its checkpoint's unless the flag is given")
    a("--drop_penalty", type=float, default=-30.0, help=f"--task {DEXGO_TASK}: the reward of a drop, in the "
      "simulator's and imagination's reward alike (finite, <= 0); -30 the paper's (ruling P3-u: a larger one "
      "makes the policy weigh drops, a recorded deviation). A resumed run (--init_parts all) keeps its "
      "checkpoint's unless the flag is given")
    a("--keep_full_states", action="store_true", help=f"--task {DEXGO_TASK}: every checkpoint also keeps the full "
      "state (last.*'s content) as state_NNNNNN.* beside ckpt_NNNNNN, so a run can be replayed from any checkpoint: "
      "--init_from DIR/state_NNNNNN --init_parts all into a new --log_dir (ruling P3-i; ~24 MB each at the preset's sizes)")
    a("--late_from", type=int, default=0, help="from this iteration on (0: never), the policy update uses --late_pi_batch "
      "starts and --late_critic_epochs, the world model --late_wm_batches updates and the termination head --late_head_every "
      "(each default: unchanged)")
    a("--late_pi_batch", type=int, default=None)
    a("--late_wm_batches", type=int, default=None)
    a("--late_critic_epochs", type=int, default=None)
    a("--late_head_every", type=int, default=None)
    a("--pi_ema", type=float, default=0.0, help="Polyak average of the actor's weights (decay per policy update; 0: off): "
      "checkpoints store and evaluate it, training goes on with the live actor")
    a("--pi_opt", default="adam", choices=["adam", "muon"])
    a("--pi_muon_scale", type=float, default=0.2, help="with --pi_opt muon: the hidden matrices' update RMS per unit "
      "step size (the other actor parameters keep Adam at the same step size)")
    a("--pi_beta1", type=float, default=0.9, help="the actor's Adam beta1 (Dex-Supermimic: 0.9)")
    a("--pi_beta2", type=float, default=0.95, help="the actor's Adam beta2 (Dex-Supermimic: 0.95; 0.999 = Adam's default)")
    a("--wm_opt", default="adam", choices=["adam", "muon"])
    a("--start_recent", type=int, default=0, help="imagined starts from the newest this many simulator steps of the replay "
      "(0: the whole buffer, upstream); the world model keeps sampling all of it")
    a("--wm_hand_geom", action="store_true", help="the world model also gets the hand's points (cage bodies, fingertips) "
      "in the cube's body frame (learner.hand_in_cube)")
    a("--wm_geom_reuse_fk", action="store_true", help="with --wm_hand_geom: the world-model window's later steps reuse the "
      "termination head's kinematics of the previous predicted state (stop-gradient) instead of a pass of their own")
    a("--wm_hand_sdf", action="store_true", help="with --wm_hand_geom: also each hand point's signed distance to the "
      "cube's box (learner.box_sdf)")
    a("--wm_hand_vel", action="store_true", help="with --wm_hand_geom: also each hand point's velocity relative to the "
      "cube in the cube's frame (learner.hand_vel_in_cube)")
    a("--wm_kin_prior", action="store_true", help="the world model's joint-angle, cube-position and cube-rotation changes "
      "are the kinematic integral of its predicted velocities plus a learned residual (networks.kinematic_delta)")
    a("--wm_geom_sg", action="store_true", help="with --wm_hand_geom: world-model training takes no gradient through the "
      "hand kinematics of its predicted states (the states themselves keep theirs); imagination is unchanged")
    a("--head_every", type=int, default=1, help="the termination head trains on every k-th world-model batch only (the "
      "last of an iteration's batches always); 1 = every batch (upstream)")
    a("--freeze_head", action="store_true", help="diagnostic: the termination head is fixed - no gradient steps, no "
      "normalizer updates (use with --init_from ... --init_parts fail)")
    a("--stagger_starts", action="store_true", help="the training worlds' first episodes end at a uniform 1..max steps "
      "(later ones at the full length), so their ages spread out instead of every world timing out together "
      "(upstream: all start together)")
    a("--wm_gravity", action="store_true", help="the world model also gets gravity in the palm frame (the mount's pitch is "
      "drawn per episode; palm-frame states alone do not show it; Dex-Supermimic: off)")
    a("--wm_cube_sym", action="store_true", help="world-model training windows relabel the cube's body axes by one of its 24 "
      "rotations each (R -> R S): the box cube's physics is symmetric (equal sides, isotropic inertia, one friction; "
      "up to the hidden +-3 mm COM offset), so each window stands for 24")
    a("--wm_wd", type=float, default=0.0, help="with --wm_opt muon: decoupled weight decay p <- p (1 - lr wd) of the world "
      "model's hidden matrices (0: none, upstream); lr includes --wm_lr_mult")
    a("--precision", default="auto", choices=["auto", "bf16", "fp32", "mixed"], help="matmul precision; mixed: the world "
      "model and the critic in bf16, the actor and the termination head in fp32 (upstream's autocast layout)")
    a("--imag_starts_holdout", action="store_true", help="imagination starts from the valid rows of all worlds, the "
      "held-out ones included (upstream; default: the training worlds only)")
    a("--ln_bf16", action="store_true")
    a("--hard_task", action="store_true", help="imagination with the simulator's hard goal / cage logic (upstream: soft)")
    a("--exact_com", action="store_true", help="exact rigid-body physics of the randomized cube COM (upstream: off)")
    a("--release_layout", action="store_true", help="the released checkpoints' layout (upstream's first commit): per-geom "
      "friction + gains as the simulator context (106), 3 DR ratios in the critic frame, a 512-256-128 critic")
    a("--head_true_memory", default="recorded", choices=["recorded", "next"], help="the termination head's true training "
      "branch: x1 with the recorded (pre-step) memory (Dex-Supermimic) or with the next memory recursed on x1 (--task "
      f"{DEXGO_TASK}: always next, DexGoLearner's; parse records it so)")
    a("--holdout_every", type=int, default=50)
    a("--log_every", type=int, default=50)
    a("--ckpt_every", type=int, default=500)
    a("--eval_envs", type=int, default=64)
    a("--eval_steps", type=int, default=1500)
    a("--keep_all_ckpts", action="store_true")
    a("--profile", action="store_true")
    a("--overlap", action=argparse.BooleanOptionalAction, default=False,
      help="actor | learner: iteration i's world-model and policy updates run on a learner thread (own GPU stream) on "
           "the buffer up to i - 1 while the simulator collects with the actor of i - 1; the normalizer updates of the "
           "collection are applied afterwards (the humanoid trainer's --overlap)")
    a("--sim_threads", type=int, default=None)
    args = p.parse_args(argv)
    unset = object()  # argparse leaves a name already in the namespace alone unless the command line sets it
    given = {k for k, v in vars(p.parse_args(argv, argparse.Namespace(**dict.fromkeys(vars(args), unset)))).items() if v is not unset}
    if args.task in TASK_PRESETS:  # the pen's default recipe is the faithful pen preset, not the cube's; DexGO's its own
        if "preset" not in given:
            args.preset = TASK_PRESETS[args.task]
        elif PRESETS[args.preset].get("task") != args.task:
            kind = {None: "reorientation", PEN_TASK: "pen-spin", DEXGO_TASK: "DexGO"}[PRESETS[args.preset].get("task")]
            name = "pen" if args.task == PEN_TASK else args.task
            p.error(f"--preset {args.preset} is a {kind} preset, not for --task {args.task}; "
                    f"{name} presets: {', '.join(n for n in sorted(PRESETS) if PRESETS[n].get('task') == args.task)}")  # fmt: skip
    for k, v in PRESETS[args.preset].items():  # a preset sets what the command line left out
        if k not in given:
            setattr(args, k, v)
    _check_task_options(p, args, given)
    if args.task == DEXGO_TASK:  # DexGoLearner always uses the next memory (ruling T7-c: not an error, recorded as used)
        args.head_true_memory = "next"
        if args.init_from and args.init_parts == "all" and "wrist_track" not in given:
            args.wrist_track = resumed_wrist_track(args.init_from, args.wrist_track)
        if args.init_from and args.init_parts == "all" and "wrist_pos_step" not in given:
            args.wrist_pos_step = resumed_wrist_pos_step(args.init_from, args.wrist_pos_step)
        if args.init_from and args.init_parts == "all" and "torque_weight" not in given:
            args.torque_weight = resumed_torque_weight(args.init_from, args.torque_weight)
        if args.init_from and args.init_parts == "all" and "drop_penalty" not in given:
            args.drop_penalty = resumed_drop_penalty(args.init_from, args.drop_penalty)
            if not (math.isfinite(args.drop_penalty) and args.drop_penalty <= 0):  # the resumed value too
                p.error(f"--drop_penalty: the checkpoint's {args.drop_penalty!r} is not a finite reward <= 0")
    return args


def resumed_wrist_track(init_from: str, default: str) -> str:
    """A resumed DexGO run's wrist tracking when --wrist_track is not given: the checkpoint's run's (its meta's args;
    "snap" for a run from before the option, ruling P3-m), not the preset's, so a resume never changes the simulator
    silently. default where the checkpoint's meta cannot be read (the resume then fails on it)."""
    try:
        with open(checkpoint_path(init_from) + ".json") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return default
    return (meta.get("args") or {}).get("wrist_track", "snap")


def resumed_wrist_pos_step(init_from: str, default: float) -> float:
    """A resumed DexGO run's wrist translation step when --wrist_pos_step is not given: the checkpoint's run's (its
    meta's args; 0.03, the paper's, for a run from before the option, ruling P3-p), not the preset's. default where the
    checkpoint's meta cannot be read (the resume then fails on it)."""
    try:
        with open(checkpoint_path(init_from) + ".json") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return default
    return (meta.get("args") or {}).get("wrist_pos_step", 0.03)


def resumed_torque_weight(init_from: str, default: float) -> float:
    """A resumed DexGO run's torque weight when --torque_weight is not given: the checkpoint's run's (its meta's args;
    0.01, the paper's, for a run from before the option, ruling P3-t). default where the checkpoint's meta cannot be
    read (the resume then fails on it)."""
    try:
        with open(checkpoint_path(init_from) + ".json") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return default
    return (meta.get("args") or {}).get("torque_weight", 0.01)


def resumed_drop_penalty(init_from: str, default: float) -> float:
    """A resumed DexGO run's drop penalty when --drop_penalty is not given: the checkpoint's run's (its meta's args;
    -30, the paper's, for a run from before the option, ruling P3-u). default where the checkpoint's meta cannot be
    read (the resume then fails on it)."""
    try:
        with open(checkpoint_path(init_from) + ".json") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return default
    return (meta.get("args") or {}).get("drop_penalty", -30.0)


INIT_PARTS = ("pi", "wm", "fail", "critic")  # --init_parts' learner parts; DexGO also curriculum, or all alone


def _check_init_parts(p: argparse.ArgumentParser, args, given: set) -> None:
    """--init_parts names known parts and needs --init_from (given alone it would be ignored); DexGO's curriculum and all
    (alone) are checked with the other DexGO options."""
    if "init_parts" in given and not args.init_from:
        p.error("--init_parts needs --init_from (the checkpoint to take the parts from)")
    parts = args.init_parts.split(",")
    unknown = [q for q in parts if q not in (*INIT_PARTS, "curriculum", "all")]
    if unknown:
        p.error(f"--init_parts {args.init_parts}: unknown part(s) {', '.join(unknown)} (parts: "
                f"{', '.join(INIT_PARTS)}; --task {DEXGO_TASK} also curriculum, or all alone)")  # fmt: skip
    if "all" in parts and len(parts) > 1:
        p.error("--init_parts all stands alone (it resumes every part)")


def _check_task_options(p: argparse.ArgumentParser, args, given: set) -> None:
    """Options of another task are errors, not ignored: the reorient-only ones (REORIENT_ONLY, the cube's observation
    outliers) for the pen and DexGO, the pen's presets and options for the reorient tasks and DexGO, DexGO's for the
    others."""
    _check_init_parts(p, args, given)
    if args.task == DEXGO_TASK:
        bad = [f"--{k}" for k, v in REORIENT_ONLY.items() if getattr(args, k) != v]
        bad += ["--imag_obs_noise no_outliers"] if args.imag_obs_noise == "no_outliers" else []
        bad += ["--recipe"] if "recipe" in given else []
        bad += ["--imag_vel_noise_4x"] if args.imag_vel_noise_4x else []
        if bad:
            p.error(f"{', '.join(bad)}: reorientation or pen-spin options, not for --task {DEXGO_TASK}")
        if args.num_objects < 0:
            p.error("--num_objects must be >= 0 (0: every training object with grasps)")
        if args.wrist_noise_mult < 0:
            p.error("--wrist_noise_mult must be >= 0")
        if not 0 < args.wrist_pos_step <= 0.05:
            p.error("--wrist_pos_step must be in (0, 0.05] m per control step")
        if not (math.isfinite(args.goal_kernel_wide) and args.goal_kernel_wide >= 0):
            p.error("--goal_kernel_wide must be a finite width >= 0 (0: off, the paper's reward)")
        if not (math.isfinite(args.torque_weight) and args.torque_weight >= 0):
            p.error("--torque_weight must be a finite weight >= 0 (0.01: the paper's)")
        if not (math.isfinite(args.drop_penalty) and args.drop_penalty <= 0):
            p.error("--drop_penalty must be a finite reward <= 0 (-30: the paper's)")
        return
    bad = [f"--preset {args.preset}"] if PRESETS[args.preset].get("task") == DEXGO_TASK else []
    bad += [f"--{k}" for k in ("grasp_library", "num_objects", "wrist_noise_mult", "goal_kernel_wide",
                               "keep_full_states", "wrist_track", "wrist_pos_step", "torque_weight",
                               "drop_penalty") if k in given]  # fmt: skip
    bad += [f"--init_parts {q}" for q in ("curriculum", "all") if q in args.init_parts.split(",")]
    if bad:
        p.error(f"{', '.join(bad)}: DexGO options, for --task {DEXGO_TASK} only")
    if args.task == PEN_TASK:
        bad = [f"--{k}" for k, v in REORIENT_ONLY.items() if getattr(args, k) != v]
        bad += ["--imag_obs_noise no_outliers"] if args.imag_obs_noise == "no_outliers" else []
        if bad:
            p.error(f"{', '.join(bad)}: reorientation options (the cube's geometry, symmetry, goals, COM, outliers, "
                    f"cage, release layout or staggered starts), not for --task {PEN_TASK}")  # fmt: skip
    else:
        bad = [f"--preset {args.preset}"] if PRESETS[args.preset].get("task") == PEN_TASK else []
        bad += [f"--{k}" for k in ("recipe", "imag_vel_noise_4x") if k in given]
        if bad:
            p.error(f"{', '.join(bad)}: pen-spin options, for --task {PEN_TASK} only")


def _late(it: int, args) -> bool:
    return args.late_from > 0 and it >= args.late_from


def pi_batch_at(it: int, args) -> int:
    """The policy update's number of starts at iteration ``it`` (--late_pi_batch from --late_from on)."""
    return args.late_pi_batch if _late(it, args) and args.late_pi_batch else args.pi_batch


def wm_batches_at(it: int, args) -> int:
    """The world model's updates at iteration ``it`` (--late_wm_batches from --late_from on)."""
    return args.late_wm_batches if _late(it, args) and args.late_wm_batches else args.wm_batches


def critic_epochs_at(it: int, args) -> int:
    """The critic's epochs at iteration ``it`` (--late_critic_epochs from --late_from on)."""
    return args.late_critic_epochs if _late(it, args) and args.late_critic_epochs else args.critic_epochs


def head_every_at(it: int, args) -> int:
    """The termination head's batch interval at iteration ``it`` (--late_head_every from --late_from on)."""
    return args.late_head_every if _late(it, args) and args.late_head_every else args.head_every


def noise_factors(n: int, spread: float, seed: int) -> mx.array:
    """--action_noise_spread: per-world factors on the action noise, evenly spaced over [1 - spread, 1 + spread] and
    shuffled over the worlds (n, 1); all ones without a spread (the same draws as without the flag)."""
    if spread <= 0:
        return mx.array(1.0)
    f = np.linspace(1.0 - spread, 1.0 + spread, n, dtype=np.float32)
    return mx.array(np.random.default_rng(seed + 11).permutation(f)[:, None])


def ar1_noise(prev: mx.array | None, rho: float, shape) -> mx.array:
    """--action_noise_rho: the collection's unit noise as an AR(1) process per world and joint, e_t = rho e_(t-1) +
    sqrt(1 - rho^2) n_t: the stationary std stays 1 (white noise's marginal) and lag k correlates rho^k, so the
    targets' EMA filter passes more of it (white noise at 50 Hz mostly averages out there). rho 0: white noise."""
    n = mx.random.normal(shape)
    if rho <= 0 or prev is None:
        return n
    return rho * prev + math.sqrt(1.0 - rho * rho) * n


def action_noise_at(it: int, args) -> float:
    """The collection's action noise at iteration ``it``."""
    if args.action_noise_end is None:
        return args.action_noise
    f = min(max((it - args.action_noise_decay_from) / max(args.action_noise_decay_to - args.action_noise_decay_from, 1), 0.0), 1.0)
    return (1.0 - f) * args.action_noise + f * args.action_noise_end


def pi_lr_scale(it: int, args) -> float:
    """The actor's step-size factor at iteration ``it`` (1 without --pi_lr_end_mult)."""
    if args.pi_lr_end_mult is None:
        return 1.0
    f = min(max((it - args.pi_lr_decay_from) / max(args.pi_lr_decay_to - args.pi_lr_decay_from, 1), 0.0), 1.0)
    return (args.pi_lr_mult + f * (args.pi_lr_end_mult - args.pi_lr_mult)) / args.pi_lr_mult


def fields(N: int, num_contacts: int = 32) -> dict:
    f32, b = np.float32, np.bool_
    return {"x": ((58,), f32), "x1": ((58,), f32), "push": ((58,), f32), "u": ((20,), f32), "c": ((20,), f32),
            "action": ((20,), f32), "m": ((MEM_DIM,), f32), "aux": ((AUX_DIM,), f32), "hist": ((3, 69), f32),
            "contact": ((num_contacts,), f32), "reward": ((), f32), "terminated": ((), b), "done": ((), b), "valid": ((), b)}  # fmt: skip


def pen_fields(env) -> dict:
    """The pen's replay fields: its environment's record (pen.sim.PenEnv.replay_fields) without push, always zero there
    (the pen's disturbances are wrenches) and read by nothing: 0.5 GB less at 2,048 worlds x 1,000 steps."""
    return {k: v for k, v in env.replay_fields().items() if k != "push"}


def sanitize_record(rec: dict) -> tuple[dict, int]:
    """DexGO: the record as the replay holds it. A world that broke during the step can leave non-finite values in its
    row (the environment marks it invalid); the learner's masks multiply, so one NaN in a masked step would still
    poison an update (and the hold-out loss, the normalizers). Every row with a non-finite float is made invalid and
    finite: a non-finite x becomes the learner's placeholder state (at rest, identity rotations), a non-finite x1 the
    (finite) x, any other non-finite value 0; the flags and the other rows stay. Returns (record, the number of rows
    the environment called valid that it made invalid): rec itself when every value is finite, else a new dict with
    new arrays for the fields it changed (the caller's arrays are never written)."""
    from .dexgo.learner import PLACEHOLDER_STATE

    n = len(rec["valid"])
    finite = {k: np.isfinite(v).reshape(n, -1).all(-1) for k, v in rec.items() if v.dtype.kind == "f"}
    ok = np.logical_and.reduce(list(finite.values()))
    if ok.all():
        return rec, 0
    out = dict(rec, valid=rec["valid"] & ok)
    for k in ("x", "x1", *(k for k in finite if k not in ("x", "x1"))):
        bad = ~finite[k]
        if not bad.any():
            continue
        v = rec[k].copy()
        if k == "x":
            v[bad] = PLACEHOLDER_STATE
        elif k == "x1":
            v[bad] = out["x"][bad]
        else:
            v[bad] = np.nan_to_num(v[bad], nan=0.0, posinf=0.0, neginf=0.0)
        out[k] = v
    return out, int((rec["valid"] & ~ok).sum())


def valid_rows(rec: dict, rows: np.ndarray) -> np.ndarray:
    """DexGO: the rows among ``rows`` (the training worlds) whose record is valid: the normalizers' input (a broken
    world's row is left out; skipping the whole batch for it would starve them)."""
    return rows[rec["valid"][rows]]


def restore_curriculum(env, tree: dict) -> None:
    """--init_parts curriculum (DexGO): the environment's curriculum continues from a checkpoint's (load_tree's dict;
    the state_dict in its meta, _save_dexgo's). The episodes already running keep the tasks they were drawn with."""
    state = tree.get("meta", {}).get("curriculum")
    if state is None:
        raise ValueError("the checkpoint's meta holds no curriculum state (not a DexGO checkpoint)")
    env.curriculum.load_state_dict(state)


OPTIMIZERS = ("opt_pi", "opt_wm", "opt_fail", "opt_v")  # the learner's optimizers: DexGO's last.* keeps their state


def checkpoint_path(path: str) -> str:
    """--init_from's checkpoint (without .safetensors): the path itself, or a run directory's last.*."""
    return os.path.join(path, "last") if os.path.isdir(path) else path.removesuffix(".safetensors")


def resumes_in_place(args) -> bool:
    """--init_parts all from a checkpoint in --log_dir itself: the run continues in its own directory."""
    if not (args.init_from and args.init_parts == "all"):
        return False
    return os.path.realpath(os.path.dirname(checkpoint_path(args.init_from))) == os.path.realpath(args.log_dir)


def check_log_dir(args) -> None:
    """DexGO (ruling M2): a run writes into a new or empty --log_dir; a non-empty one only to resume the run it holds
    (--init_from DIR or DIR/last --init_parts all), which then keeps its logs up to the resumed checkpoint. Another run's
    files would mix with this one's: checkpoints.csv and train_log.csv rows twice over, its checkpoints overwritten. A
    kept state (--keep_full_states' state_NNNNNN) resumes into a new directory: in place it would cut the run's logs
    back to its iteration."""
    if args.task != DEXGO_TASK or not os.path.isdir(args.log_dir) or not os.listdir(args.log_dir):
        return
    if resumes_in_place(args):
        if os.path.basename(checkpoint_path(args.init_from)) != "last":
            raise SystemExit(f"--init_from {args.init_from}: a kept state resumes into a new or empty --log_dir (a replay; "
                             "in place it would cut this run's logs back to it)")  # fmt: skip
        return
    raise SystemExit(f"--log_dir {args.log_dir} is not empty: a DexGO run needs a new or empty directory, or resumes the "
                     f"run there with --init_from {args.log_dir} --init_parts all")  # fmt: skip


def _load_module(mod, saved: dict, name: str) -> None:
    """mod's parameters (its normalizers included) from a checkpoint's, which must have the same names and shapes."""
    have = {k: tuple(v.shape) for k, v in flat(mod.parameters()).items()}
    if have != {k: tuple(v.shape) for k, v in saved.items()}:
        raise ValueError(f"{name}: the checkpoint's parameters do not match this run's (another network size?)")
    mod.update(unflat(saved))


def _load_optimizer(opt, saved: dict, name: str) -> None:
    """A MuonAdam's state (its step count, Adam moments and Muon buffers), in place: the compiled updates hold its dicts."""
    st = opt.state
    for g in ("m", "v", "buf"):
        if {k: tuple(v.shape) for k, v in st[g].items()} != {k: tuple(v.shape) for k, v in saved.get(g, {}).items()}:
            raise ValueError(f"{name}: the checkpoint's optimizer state does not match this run's")
    st["t"] = saved["t"]
    for g in ("m", "v", "buf"):
        for k in st[g]:
            st[g][k] = saved[g][k]


def resume_dexgo(L, env, tree: dict, path: str) -> dict:
    """--init_parts all (DexGO, ruling I3): the run continues from a checkpoint's full state (last.*, _save_dexgo's):
    the live actor (pi_live, else pi), the world model, the termination head and the critic with their normalizers, the
    four optimizers' states and the curriculum, whose tasks and widths the environment's episodes then restart from;
    the caller restores the policy average (pi) and continues the iteration count, the training clock (the meta's
    wall_time) and the simulator steps from the meta. Not restored: the replay (a warm-up refills it, on the clock), the
    random streams and the episodes that were running. Returns {iteration, wall_time, sim_steps, resumed_from: the
    meta's earlier resumes and this one}."""
    meta = tree["meta"]
    if meta.get("args", {}).get("task") != DEXGO_TASK:
        raise ValueError(f"{path}: not a DexGO checkpoint")
    missing = [k for k in ("pi", "wm", "fail", "critic", *OPTIMIZERS) if k not in tree]
    if missing or not math.isfinite(float(meta.get("wall_time", math.nan))):
        raise ValueError(f"{path}: no full DexGO learner state to resume ({', '.join(missing) or 'wall_time'} missing)")
    _load_module(L.actor, tree.get("pi_live", tree["pi"]), "pi")
    for name, mod in (("wm", L.wm), ("fail", L.fail), ("critic", L.critic)):
        _load_module(mod, tree[name], name)
    for name in OPTIMIZERS:
        _load_optimizer(getattr(L, name), tree[name], name)
    restore_curriculum(env, tree)
    env.restart_episodes()  # the episodes drawn at construction came from a fresh curriculum
    record = {"checkpoint": os.path.abspath(path), "iteration": int(meta["iteration"]),
              "wall_time": float(meta["wall_time"]), "sim_steps": int(meta["sim_steps"]),
              "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    return {"iteration": record["iteration"], "wall_time": record["wall_time"], "sim_steps": record["sim_steps"],
            "resumed_from": [*meta.get("resumed_from", []), record]}  # fmt: skip


def trim_csv(path: str, upto: int, header: str) -> None:
    """A resume in place: the run's CSV log keeps its complete rows of iterations <= upto (the rows a crashed run wrote
    after its last checkpoint go; the resumed run writes its own). Its header must be ``header``."""
    if not os.path.exists(path):
        return
    lines = open(path).read().splitlines()
    if not lines or lines[0] != header.rstrip("\n"):
        raise SystemExit(f"{path}: its columns are not this run's, so the resumed run cannot append to it")
    n = len(lines[0].split(","))
    keep = [ln for ln in lines[1:] if len(ln.split(",")) == n and int(ln.split(",")[0]) <= upto]
    with open(path, "w") as f:
        f.write("\n".join([lines[0], *keep]) + "\n")


def episode_lengths(info: dict, dexgo: bool) -> list:
    """The ended episodes' lengths for the log's ep_len: DexGO's without the unstable ones (their length is where the
    simulator broke, not an outcome)."""
    n = info["episode_len"]
    return (n[~info["episode_unstable"]] if dexgo else n).tolist()


def dexgo_env(args):
    """DexGO's training environment: the training objects that have grasps in --grasp_library's train split (loaded
    identity-checked against them), the first --num_objects of them (0: all), in DexGoTaskEnv's train mode (its wrist
    action in the wrist frame, plan Call 1), its reward with --goal_kernel_wide's wide goal kernel, its wrist tracking
    --wrist_track's, its wrist translation step --wrist_pos_step's, its torque weight --torque_weight's, its
    drop's reward --drop_penalty's."""
    from .dexgo.grasps import load_library
    from .dexgo.objects import train_objects
    from .dexgo.sim import DexGoTaskEnv

    path = os.path.join(args.grasp_library, "train")
    candidates = train_objects()
    library = load_library(path, candidates)
    objects = [o for o in candidates if library.get(o.oid)]
    if not objects or len(objects) < args.num_objects:
        raise ValueError(f"{path}: {len(objects)} training objects with grasps, {args.num_objects or 'at least 1'} needed")
    objects = objects[: args.num_objects or None]
    env = DexGoTaskEnv(args.num_envs, objects, {o.oid: library[o.oid] for o in objects}, seed=args.seed,
                       nthread=args.sim_threads, goal_kernel_wide=args.goal_kernel_wide,
                       wrist_track=args.wrist_track, wrist_pos_step=args.wrist_pos_step,
                       torque_weight=args.torque_weight, drop_penalty=args.drop_penalty)  # fmt: skip
    if env.env.action_frame != "wrist":
        raise RuntimeError("DexGO trains with the wrist action in the wrist frame (plan Call 1)")
    n = sum(len(library[o.oid]) for o in objects)
    print(f"[dex] {DEXGO_TASK}: {len(objects)} objects, {n} grasps from {path}; wrist tracking {env.wrist_track} "
          f"(--wrist_track, ruling P3-m), translation step {env.wrist_pos_step:g} m (--wrist_pos_step, ruling P3-p)",
          flush=True)  # fmt: skip
    return env


def apply_precision(args, L, *actors) -> None:
    """--precision mixed: the actors' and the termination head's MLPs compute in fp32 (cdt None), the world model's and
    the critic's follow the global bf16. ``actors``: the other actor instances the run holds (--pi_ema's average, the
    overlap collection's snapshot); call again after creating one. Idempotent; a no-op for the other precisions."""
    if args.precision != "mixed":
        return
    networks.set_compute_dtype(mx.bfloat16)
    for m in (L.actor, L.fail, *actors):
        m.net.cdt = None


def main(argv=None):
    args = parse(argv)
    check_log_dir(args)  # DexGO: a new or empty directory, or a resume in place
    in_place = args.task == DEXGO_TASK and resumes_in_place(args)
    os.makedirs(args.log_dir, exist_ok=True)
    info = hw.detect()
    if args.precision == "auto":
        args.precision = "bf16" if hw.matmul_tflops(mx.bfloat16) >= 0.95 * hw.matmul_tflops(mx.float32) else "fp32"
    if args.precision in ("bf16", "mixed"):
        networks.set_compute_dtype(mx.bfloat16)
    networks.set_ln_lowp(args.ln_bf16)
    kinematics.set_analytic_vjp(args.fk_grad == "analytic")
    try:
        if info.get("max_recommended_working_set_size"):
            mx.set_wired_limit(int(info["max_recommended_working_set_size"]))
    except Exception:
        pass
    # a resume in place keeps the run's args.json and records its own beside it
    args_file = f"args_resumed_{time.strftime('%Y%m%d_%H%M%S')}.json" if in_place else "args.json"
    json.dump(vars(args) | {"hw": {k: v for k, v in info.items() if isinstance(v, (int, float, str))}}, open(os.path.join(args.log_dir, args_file), "w"), indent=1)
    print(f"[dex] {args.preset}: {args.num_envs} worlds, WM {args.wm_hidden} x {args.wm_batches} updates, {args.precision}", flush=True)

    from .sim import DexEnv

    pen, dexgo = args.task == PEN_TASK, args.task == DEXGO_TASK
    max_common = args.warmup_steps + int(args.iterations / args.utd)
    if pen:
        from .pen.learner import PenLearner
        from .pen.sim import PenEnv

        env = PenEnv(args.num_envs, seed=args.seed, recipe=args.recipe, nthread=args.sim_threads)
    elif dexgo:
        from .dexgo.env import UNSTABLE_CAUSES
        from .dexgo.learner import PI_DIAGNOSTICS, DexGoLearner

        env = dexgo_env(args)
    else:
        env = DexEnv(args.num_envs, seed=args.seed, max_common_steps=max_common, nthread=args.sim_threads, exact_com=args.exact_com, stagger_starts=args.stagger_starts,
                     release_layout=args.release_layout, task=args.task)  # fmt: skip
    lcfg = LearnerCfg(wm_hidden=tuple(int(h) for h in args.wm_hidden.split(",")), wm_window=args.wm_window, wm_batch=args.wm_batch,
                      pi_batch=args.pi_batch, horizon=args.horizon, critic_epochs=args.critic_epochs,
                      critic_minibatches=args.critic_minibatches, critic_rows=args.critic_rows, lr=args.lr, wm_lr_mult=args.wm_lr_mult, pi_lr_mult=args.pi_lr_mult, critic_lr_mult=args.critic_lr_mult, pi_lam=args.pi_lam, imag_obs_noise=args.imag_obs_noise != "off", imag_obs_outliers=args.imag_obs_noise == "full",
                      pi_opt=args.pi_opt, wm_opt=args.wm_opt, wm_wd=args.wm_wd, wm_gravity=args.wm_gravity, wm_hand_geom=args.wm_hand_geom, wm_geom_reuse_fk=args.wm_geom_reuse_fk, wm_hand_sdf=args.wm_hand_sdf, wm_hand_vel=args.wm_hand_vel, wm_kin_prior=args.wm_kin_prior, wm_geom_sg=args.wm_geom_sg, soft_task=not args.hard_task, pi_beta1=args.pi_beta1, pi_muon_scale=args.pi_muon_scale, pi_beta2=args.pi_beta2,
                      head_true_memory=args.head_true_memory, act_grad_clip=args.act_grad_clip, failure_clip=args.failure_clip,
                      imag_goal_frac=args.imag_goal_frac, imag_goal_max=args.imag_goal_max, imag_vel_noise_4x=args.imag_vel_noise_4x,
                      **({"critic_hidden": (512, 256, 128)} if args.release_layout else {}))  # fmt: skip
    if pen:
        L = PenLearner(env.task, env.xi.shape[1], lcfg, seed=args.seed, ref=env.ref)
    elif dexgo:  # the head's true branch always on the next memory (L.cfg.head_true_memory), whatever the flag says
        # imagination's reward takes the simulator's wide goal kernel (--goal_kernel_wide; 0: the paper's reward)
        L = DexGoLearner(env.task, env.xi.shape[1], lcfg, seed=args.seed, goal_kernel_wide=env.goal_kernel_wide,
                        torque_weight=env.torque_weight, drop_penalty=env.drop_penalty)  # fmt: skip
        if L.torque_weight != 0.01:  # reward.W_TORQUE, the paper's
            print(f"[dex] {DEXGO_TASK}: torque weight {env.torque_weight:g} (simulator {env.torque_weight:g}, "
                  f"imagination {L.torque_weight:g}; --torque_weight, ruling P3-t; the paper's 0.01)", flush=True)
        if L.drop_penalty != -30.0:  # reward.R_DROP, the paper's
            print(f"[dex] {DEXGO_TASK}: drop penalty {env.drop_penalty:g} (simulator {env.drop_penalty:g}, "
                  f"imagination {L.drop_penalty:g}; --drop_penalty, ruling P3-u; the paper's -30)", flush=True)
        if L.goal_kernel_wide > 0:
            print(f"[dex] {DEXGO_TASK}: wide goal kernel W = {env.goal_kernel_wide:g} beside the paper's (simulator "
                  f"{env.goal_kernel_wide:g}, imagination {L.goal_kernel_wide:g}; --goal_kernel_wide, ruling P3-h)",
                  flush=True)  # fmt: skip
    else:
        L = Learner(env.task, env.xi.shape[1], lcfg, seed=args.seed)
    apply_precision(args, L)  # --precision mixed puts every actor and the termination head in fp32: new actor copies must go through it
    # --init_parts all (DexGO): the resumed run's iteration, clock, simulator steps and resume history; else a fresh start
    resume, tree = {"iteration": 0, "wall_time": 0.0, "sim_steps": 0, "resumed_from": None}, None
    if args.init_from:
        tree = load_tree(checkpoint_path(args.init_from))
        if args.init_parts == "all":  # DexGO only (parse)
            resume = resume_dexgo(L, env, tree, checkpoint_path(args.init_from))
            if resume["iteration"] >= args.iterations:
                raise SystemExit(f"{args.init_from} is at iteration {resume['iteration']}: nothing to resume with "
                                 f"--iterations {args.iterations}")  # fmt: skip
            print(f"[dex] resuming {args.init_from} at iteration {resume['iteration']}, {resume['wall_time'] / 3600:.3f} h "
                  f"of training", flush=True)  # fmt: skip
        else:
            mods = {"pi": L.actor, "wm": L.wm, "fail": L.fail, "critic": L.critic}
            for part in args.init_parts.split(","):
                if part == "curriculum":  # DexGO only (parse)
                    restore_curriculum(env, tree)
                else:
                    mods[part].update(unflat(tree[part]))
            print(f"[dex] {args.init_parts} from {args.init_from}", flush=True)
    it0 = resume["iteration"]
    L.freeze_head = args.freeze_head  # read when the compiled updates are traced (first call), after this point
    if args.freeze_head and not (args.init_from and "fail" in args.init_parts.split(",")):
        print("[dex] warning: --freeze_head without --init_from ... fail freezes a randomly initialized head", flush=True)
    # DexGO: its environment's record (per-step context xi, memory, observation and force pulse)
    rfields = pen_fields(env) if pen else env.replay_fields() if dexgo else fields(args.num_envs, env.task.num_contacts)
    # DexGO's failure pool: terminations of valid rows only (an unstable world's row is terminated but invalid, masked)
    buf = DexReplay(args.buffer_steps, args.num_envs, rfields, seed=args.seed, failure_valid_only=dexgo)
    rng = np.random.default_rng(args.seed + 1)
    hold_rng = np.random.default_rng(args.seed + 2)  # the logged hold-out loss's draws, apart from training's
    xi_np, bias_np = env.xi, None if dexgo else env.bias  # DexGO's windows and starts carry their own steps' xi
    rows = buf.train_envs  # held-out worlds never feed training statistics
    xi_train = mx.array(xi_np[rows])
    norm_keys = ("x", "x1", "u", "m", "aux", "action", "c", "contact")
    # the replay fields of world-model windows and imagined starts
    wm_keys = ["x", "x1", "push", "u", "c", "action", "m", "aux", "contact", "terminated"]
    start_keys = ["x", "m", "aux", "hist"]
    if pen:  # PenLearner.update_norms, its windows and starts: the wrench and the actuator forces, no push or palm pose
        norm_keys = ("x", "x1", "u", "m", "action", "c", "wrench", "tau")
        wm_keys = ["x", "x1", "u", "c", "action", "m", "contact", "terminated", "wrench", "tau"]
        start_keys = ["x", "m", "hist", "wrench"]
    elif dexgo:  # DexGoLearner.update_norms, its windows and starts: the record's force pulse and per-step context
        norm_keys = ("x", "x1", "u", "m", "action", "contact", "pulse", "xi")
        wm_keys = ["x", "x1", "u", "action", "m", "contact", "terminated", "pulse", "xi"]
        start_keys = ["x", "m", "hist", "xi"]

    def _norms(*a):
        """The world model's and the termination head's normalizers, from the training worlds' real transitions as
        they are collected (Learner.update_norms)."""
        L.update_norms(*a)
        return mx.array(0.0)

    _norms_update = mx.compile(_norms, inputs=[L.wm.state, L.fail.state], outputs=[L.wm.state, L.fail.state])
    # --overlap: the collection's actor, a snapshot of the learner's (parameters and input normalizer) taken before
    # each learner job; its normalizer takes the collection's observations and is handed back after the job
    obs_dim, act_dim = L.actor.norm.mean.shape[0], L.actor.net.layers[-1].weight.shape[0]  # the actor copies' sizes
    ACT = Actor(obs_dim, act_dim) if args.overlap else None
    if ACT is not None:
        apply_precision(args, L, ACT)
    act_snap = mx.compile(lambda o: ACT(o), inputs=[ACT.state], outputs=[]) if args.overlap else None

    noise_mult = noise_factors(args.num_envs, args.action_noise_spread, args.seed)
    if dexgo and args.wrist_noise_mult != 1.0:  # the wrist's six action columns' share of the noise
        noise_mult = noise_mult * mx.array(np.r_[np.full(6, args.wrist_noise_mult), np.ones(20)].astype(np.float32))
    eps = [None]  # --action_noise_rho: the noise process's last value

    def collect(n_steps: int, noise: float, stats: dict, deferred: list | None = None):
        """n_steps simulator steps. ``deferred`` (--overlap): act with the snapshot ACT and append the world-model /
        termination-head normalizer inputs to the list instead of applying them (the learner reads those norms)."""
        pi = L.actor if deferred is None else ACT
        for _ in range(n_steps):
            h = env.obs_history()
            flat_obs = env.task.flatten_history(h)
            pi.norm.update(flat_obs)
            a = L.act(flat_obs) if deferred is None else act_snap(flat_obs)
            if noise > 0:
                eps[0] = ar1_noise(eps[0], args.action_noise_rho, a.shape)
                if args.action_noise_rho > 0:
                    mx.eval(eps[0])
                a = mx.clip(a + noise * noise_mult * eps[0], -1.0, 1.0)
            rec, info_ = env.step(a)
            if dexgo:  # a broken world's row reaches the replay finite (and invalid)
                rec, n_nonfinite = sanitize_record(rec)
                stats["nonfinite"].append(n_nonfinite)
            buf.add(rec)
            if dexgo:  # the valid training rows (their own xi), every step that has one
                v = valid_rows(rec, rows)
                norm_in = (*(mx.array(rec[k][v]) for k in norm_keys), mx.array(True)) if len(v) else None
            else:
                ok = mx.array(bool(rec["valid"][rows].all()))
                norm_in = (*(mx.array(rec[k][rows]) for k in norm_keys), xi_train, ok)
            if norm_in is None:
                pass
            elif deferred is None:
                mx.eval(_norms_update(*norm_in), L.wm.state, L.fail.state)
            else:
                deferred.append(norm_in)
            if not dexgo or math.isfinite(info_["reward"]):  # DexGO's is NaN when no world was valid
                stats["reward"].append(info_["reward"])
            if dexgo:
                stats["goals"].append(info_["goals"]), stats["unstable"].append(info_["unstable"])
                stats["unstable_causes"].append(info_["unstable_causes"])
            if info_["ended"]:
                stats["ep_goals"].extend(info_["episode_goals"].tolist()), stats["ep_len"].extend(episode_lengths(info_, dexgo))
                stats["drops"].extend(info_["drops"].tolist())
            mx.eval(pi.state)

    def to_mx(w: dict) -> dict:
        out = {k: mx.array(v) for k, v in w.items() if k != "env"}
        if not dexgo:  # DexGO: the record's xi (the context in force at each step), no bias
            out["xi"] = mx.array(xi_np[w["env"]])
            if "hist" in out:
                out["bias"] = mx.array(bias_np[w["env"]])
        out.update({k: out[k].astype(mx.float32) for k in ("terminated",) if k in out})
        return out

    cube_rots, sym_rng = cube_rotations(), np.random.default_rng(args.seed + 3)

    def wm_sample() -> dict:
        w = buf.sample(args.wm_batch, args.wm_window, failure_frac=args.wm_failure_frac, failure_horizon=args.wm_failure_horizon,
                       keys=wm_keys)  # fmt: skip
        if args.wm_cube_sym:  # one of the cube's 24 rotations per window relabels its body axes
            w["sym"] = cube_rots[sym_rng.integers(0, len(cube_rots), args.wm_batch)]
        return w

    def push_scale_now() -> float:
        """Imagination's push scale: the cube's push curriculum now (the pen has no imagined pushes; DexGO's force
        pulses are the simulator's distribution, DexGoLearner's)."""
        return 0.0 if pen or dexgo else env.events.linear_progress(env.step_counter) * env.events.curriculum.adaptive.scale

    def learner_inputs(i: int) -> dict:
        """--overlap: iteration i's world-model batches and policy starts, materialized (MLX streams are per thread)."""
        wm_in = [to_mx(wm_sample()) for _ in range(wm_batches_at(i, args))]
        starts, push_scale = None, 0.0
        if i >= args.wm_only_iters:
            starts = [to_mx(buf.sample_starts(pi_batch_at(i, args), start_keys, recent=args.start_recent, holdout=args.imag_starts_holdout)) for _ in range(args.pi_steps)]
            push_scale = push_scale_now()
        mx.eval(wm_in, starts if starts is not None else [])
        return {"it": i, "wm": wm_in, "starts": starts, "push": push_scale}

    pre = None
    mx.eval(L.state)  # --overlap: the learner thread cannot evaluate arrays left lazy on this thread's stream
    EMA = None  # --pi_ema: the averaged actor (its input normalizer follows the live one's)
    if args.pi_ema > 0:
        EMA = Actor(obs_dim, act_dim)
        apply_precision(args, L, EMA)
        EMA.update(L.actor.parameters())
        if resume["resumed_from"] and "pi_live" in tree:  # a resumed policy average: the checkpoint's pi
            _load_module(EMA, tree["pi"], "pi")
        mx.eval(EMA.parameters())

    def ema_update():
        d = args.pi_ema
        EMA.update(tree_map(lambda e, p_: d * e + (1 - d) * p_, EMA.trainable_parameters(), L.actor.trainable_parameters()))
        EMA.norm.mean, EMA.norm.var, EMA.norm.count = L.actor.norm.mean, L.actor.norm.var, L.actor.norm.count
        mx.eval(EMA.parameters())

    LEARNER = LearnerThread(args.seed + 101) if args.overlap else None
    # the last four: DexGO (unstable_causes: each step's {cause: worlds}, DexGoTaskEnv.step's info)
    stats = {"reward": [], "ep_goals": [], "ep_len": [], "drops": [], "goals": [], "unstable": [], "unstable_causes": [], "nonfinite": []}  # fmt: skip
    wall0, sim0 = resume["wall_time"], resume["sim_steps"]  # a resumed run's clock and simulator steps go on (else 0)
    levels = env.curriculum.level.copy() if dexgo else None  # DexGO: the curriculum's levels at the previous log line
    t_start = time.time()
    log_step = env.step_counter  # the pen's and DexGO's rates per world-minute: the collection since the last line (+ the warm-up)
    collect(max(args.warmup_steps, args.wm_window), action_noise_at(it0, args) if it0 else args.action_noise, stats)
    log_path = os.path.join(args.log_dir, "train_log.csv")
    cols = ["iteration", "wall_h", "sim_steps", "wm_loss", "fail_loss", "wm_holdout", "pi_loss", "v_loss", "imag_survival", "sim_reward",
            "ep_goals", "ep_len", "drop_frac", "curr_adaptive", "lr", "it_per_s", "ms_collect", "ms_wm", "ms_pi"]  # fmt: skip
    if pen:  # clips completed and drops per world-minute of the collection since the last line; the curriculum level
        cols[10:14] = ["clips_per_world_min", "drops_per_world_min", "ep_len", "curriculum"]
    elif dexgo:  # goals reached and drops per world-minute of the collection since the last line, the ended episodes'
        # mean length (unstable ones left out), the curriculum's learned tasks; and since the last line the worlds that
        # broke (unstable), the rows the environment called valid that held non-finite values (sanitize_record made them
        # invalid), and the unstable worlds by cause (DexGoEnv.unstable_causes; a world counts under each of its causes)
        cols[10:14] = ["goals_per_world_min", "drops_per_world_min", "ep_len", "tasks_learned"]
        cols += ["unstable", "nonfinite_rows", *(f"unstable_{c}" for c in UNSTABLE_CAUSES)]
        # ruling P3-i: the logged iteration's policy-update diagnostics (DexGoLearner.PI_DIAGNOSTICS: the actor's pre-clip
        # gradient norm, the imagined objective by part, the mean capped p_fail, the critic's value at the starts), and
        # the tasks whose curriculum level changed since the previous line
        cols += [*PI_DIAGNOSTICS, "width_changes"]
    if in_place:  # a resume in place: the run's logs up to the resumed checkpoint, then this run's
        trim_csv(log_path, it0, ",".join(cols))
        trim_csv(os.path.join(args.log_dir, "checkpoints.csv"), it0, DEXGO_CKPT_COLS)
    log_f = open(log_path, "a" if in_place and os.path.exists(log_path) else "w")
    if log_f.tell() == 0:
        log_f.write(",".join(cols) + "\n")
    tm = {"collect": 0.0, "wm": 0.0, "pi": 0.0}
    acc, it_t0, last, eval_s = 0.0, time.time(), {}, [0.0]
    eval_csv = os.path.join(args.log_dir, "eval.csv")
    if not dexgo and not os.path.exists(eval_csv):  # DexGO's checkpoints are evaluated after the run (spec ruling 5)
        open(eval_csv, "w").write(PEN_EVAL_COLS if pen else "iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed,goals_per_world_minute,drops_per_world_minute,angle_rad_mean\n")
    for it in range(it0, args.iterations):
        lr = cosine_lr(it, args.lr, args.lr_decay_iters, args.lr_final_ratio)
        acc += 1.0 / args.utd
        n = int(acc)
        acc -= n
        switch = args.wm_only_iters + args.failure_warmup_iters
        if not args.overlap:  # upstream's order: collect, world-model updates, policy + critic update
            t = time.time()
            collect(n, action_noise_at(it, args), stats)
            tm["collect"] += time.time() - t
            t = time.time()
            nb, he = wm_batches_at(it, args), head_every_at(it, args)
            for k in range(nb):
                wm_loss, fail_loss = L.wm_update(to_mx(wm_sample()), lr, head=(nb - 1 - k) % he == 0)
            if args.profile:
                mx.eval(wm_loss, fail_loss)
            tm["wm"] += time.time() - t
            t = time.time()
            if it >= args.wm_only_iters:
                L.use_fail = mx.array(1.0 if it >= switch else 0.0)
                if pen:
                    L.level = env.level  # the emulated freeze's curriculum level
                if dexgo:  # imagination's kernel widths: the curriculum's now, not the replay's (ruling I2)
                    L.widths = env.curriculum.widths()
                push_scale = push_scale_now()
                for _ in range(args.pi_steps):
                    s = to_mx(buf.sample_starts(pi_batch_at(it, args), start_keys, recent=args.start_recent, holdout=args.imag_starts_holdout))
                    pi_loss, v_loss, surv, *diag = L.policy_update(s, lr, push_scale, rng, pi_lr_scale(it, args), critic_epochs_at(it, args))
                    if args.pi_steps > 1:
                        mx.eval(pi_loss, v_loss, surv, L.state)  # one update's graph at a time
                last.update(pi_loss=pi_loss, v_loss=v_loss, surv=surv, **(diag[0] if diag else {}))  # DexGO's diagnostics
            # the learner state too: the losses do not depend on the updated weights, and MLX would otherwise leave the
            # backward passes pending until the next collection's first action (and bill them to "collect")
            mx.eval(wm_loss, fail_loss, *last.values(), L.state)
            tm["pi"] += time.time() - t
        else:  # actor | learner (ms_wm: sampling, plus the learner on serial iterations; ms_pi: the wait after collecting)
            t = time.time()
            inp = pre if pre is not None and pre["it"] == it else learner_inputs(it)
            pre = None
            wm_in, starts, push_scale = inp["wm"], inp["starts"], inp["push"]
            if it >= args.wm_only_iters:
                L.use_fail = mx.array(1.0 if it >= switch else 0.0)
                if pen:
                    L.level = env.level
                if dexgo:
                    L.widths = env.curriculum.widths()
            ACT.update(L.actor.parameters())

            def job(wm_in=wm_in, starts=starts, lr=lr, push_scale=push_scale, pis=pi_lr_scale(it, args),
                    he=head_every_at(it, args), ce=critic_epochs_at(it, args)):
                for k, w in enumerate(wm_in):
                    wl, fl = L.wm_update(w, lr, head=(len(wm_in) - 1 - k) % he == 0)
                    mx.async_eval(wl, fl, L.state)  # the GPU starts while the rest of the job's graph is built
                res = ()
                for st in starts or ():
                    if res:
                        mx.eval(res, L.state)  # one update's graph at a time
                    res = L.policy_update(st, lr, push_scale, rng, pis, ce)
                mx.eval(wl, fl, res, L.state)
                return wl, fl, res

            LEARNER.submit(job)
            # iterations that trace (the first two, of a resumed run too, the policy's start, the termination head's
            # switch) run one side at a time: MLX's compile cache is not known to be safe to fill from two threads
            serial = it < it0 + 2 or it in (args.wm_only_iters, args.wm_only_iters + 1, switch, switch + 1) or (
                args.late_from > 0 and it in (args.late_from, args.late_from + 1))  # a new policy batch retraces
            out = LEARNER.result() if serial else None
            tm["wm"] += time.time() - t
            t = time.time()
            deferred = []
            collect(n, action_noise_at(it, args), stats, deferred)
            if it + 1 < args.iterations:  # the next job's batches, drawn while the learner runs (the same draws as at the top of it + 1)
                pre = learner_inputs(it + 1)
            tm["collect"] += time.time() - t
            t = time.time()
            wm_loss, fail_loss, res = out if out is not None else LEARNER.result()
            an, sn = L.actor.norm, ACT.norm
            an.mean, an.var, an.count = sn.mean, sn.var, sn.count
            for norm_in in deferred:
                _norms_update(*norm_in)
            mx.eval(L.wm.state, L.fail.state, L.actor.state)
            if res:
                last.update(pi_loss=res[0], v_loss=res[1], surv=res[2], **(res[3] if len(res) > 3 else {}))
            tm["pi"] += time.time() - t
        if EMA is not None and it >= args.wm_only_iters:
            ema_update()
        # training time: the checkpoints' evaluations do not count; a resumed run's goes on from its checkpoint's
        wall = wall0 + (time.time() - t_start - eval_s[0])
        if (it + 1) % args.log_every == 0 or it == it0:
            hold = float(L.wm_holdout_loss(to_mx(buf.sample(args.wm_batch, args.wm_window, holdout=True, rng=hold_rng,
                                                            keys=wm_keys))))  # fmt: skip
            k = max(1, args.log_every if it != it0 else 1)
            ips = k / max(time.time() - it_t0, 1e-9)
            it_t0 = time.time()
            ep = stats["ep_goals"]
            wm_loss = float(wm_loss)  # per step, like the hold-out loss (wm_update's loss is already divided by the window)
            if pen:
                wmin = max((env.step_counter - log_step) * args.num_envs * env.task.dt / 60, 1e-9)  # 0 steps: utd > 1
                outcome = [float(np.sum(ep)) / wmin, float(np.sum(stats["drops"])) / wmin,
                           float(np.mean(stats["ep_len"])) if ep else np.nan, float(env.level)]  # fmt: skip
            elif dexgo:  # goals as they are reached (episodes run 600 steps, chaining goals)
                wmin = max((env.step_counter - log_step) * args.num_envs * env.task.dt / 60, 1e-9)
                cur = env.curriculum.summary()
                outcome = [float(np.sum(stats["goals"])) / wmin, float(np.sum(stats["drops"])) / wmin,
                           float(np.mean(stats["ep_len"])) if stats["ep_len"] else np.nan, float(len(cur["learned"]))]  # fmt: skip
            else:
                outcome = [float(np.mean(ep)) if ep else np.nan, float(np.mean(stats["ep_len"])) if ep else np.nan,
                           float(np.mean(stats["drops"])) if ep else np.nan, env.events.curriculum.adaptive.level]  # fmt: skip
            log_step = env.step_counter
            ms = [1000 * tm[k_] / k for k_ in ("collect", "wm", "pi")]
            row = [it + 1, wall / 3600, sim0 + env.step_counter * args.num_envs, wm_loss, float(fail_loss), hold,
                   float(last.get("pi_loss", np.nan)), float(last.get("v_loss", np.nan)), float(last.get("surv", np.nan)),
                   float(np.mean(stats["reward"])) if stats["reward"] else np.nan, *outcome, lr, ips] + ms  # fmt: skip
            if dexgo:
                n_unstable, n_nonfinite = int(np.sum(stats["unstable"])), int(np.sum(stats["nonfinite"]))
                row += [n_unstable, n_nonfinite, *(sum(c[k_] for c in stats["unstable_causes"]) for k_ in UNSTABLE_CAUSES)]
                row += [float(last.get(k_, np.nan)) for k_ in PI_DIAGNOSTICS]
                row.append(int((env.curriculum.level != levels).sum()))
                levels = env.curriculum.level.copy()
            log_f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + "\n")
            log_f.flush()
            if pen:
                res_s = f"clips {row[10]:.2f} drops {row[11]:.2f} /world-min"
            elif dexgo:
                res_s = (f"goals {row[10]:.2f} drops {row[11]:.2f} /world-min, tasks {len(cur['learned'])} learned "
                         f"{len(cur['unlocked'])} unlocked, unstable {n_unstable}, non-finite {n_nonfinite}")  # fmt: skip
            else:
                res_s = f"goals/ep {row[10]:.2f} drop {row[12]:.2f}"
            print(f"it {it + 1:5d} {wall / 60:6.1f} min | wm {wm_loss:.4f} (hold-out {hold:.4f}) fail {float(fail_loss):.4f} | pi "
                  f"{float(last.get('pi_loss', np.nan)):.3f} surv {float(last.get('surv', np.nan)):.3f} | {res_s} "
                  f"| {ips:.2f} it/s, ms collect {ms[0]:.0f} wm {ms[1]:.0f} pi {ms[2]:.0f}", flush=True)  # fmt: skip
            stats = {k_: [] for k_ in stats}
            tm = {k_: 0.0 for k_ in tm}
        out_of_time = (args.max_hours is not None and wall >= args.max_hours * 3600) or it + 1 == args.stop_after
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations or out_of_time:
            t = time.time()
            if dexgo:
                _save_dexgo(args, L, env, it + 1, wall, EMA, sim0, resume["resumed_from"])
            else:
                save_checkpoint(args, L, env, it + 1, wall, eval_csv, EMA)
            eval_s[0] += time.time() - t
        if out_of_time:
            print(f"stopping at it {it + 1} (--max_hours {args.max_hours}, --stop_after {args.stop_after})", flush=True)
            break
    open(os.path.join(args.log_dir, "done"), "w").write(f"{it + 1}\n")


class LearnerThread:
    """--overlap: a worker thread with its own GPU stream (MLX streams are per thread) that runs one learner job at a
    time; MLX releases the GIL while it evaluates, so the main thread steps the CPU simulator meanwhile."""

    def __init__(self, seed: int):
        import queue
        import threading

        self.seed = seed
        self.jobs, self.results = queue.Queue(), queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        mx.random.seed(self.seed)  # a new thread's default key sequence is seeded from the clock
        stream = mx.new_stream(mx.gpu)
        while True:
            fn = self.jobs.get()
            try:
                with mx.stream(stream):
                    self.results.put(("ok", fn()))
            except BaseException as e:  # re-raised in the main thread
                self.results.put(("err", e))

    def submit(self, fn) -> None:
        self.jobs.put(fn)

    def result(self):
        kind, val = self.results.get()
        if kind == "err":
            raise val
        return val


def save_checkpoint(args, L: Learner, env, it: int, wall: float, eval_csv: str, ema=None) -> None:
    """The actor (the averaged one with --pi_ema; + the full learner state as last.*, with the live actor as
    pi_live), evaluated at once on the training task at the final curriculum (like Dex-Supermimic's evaluator); then
    the pruning of the humanoid runs (newest, best, not yet evaluated)."""
    from .evaluate import evaluate

    pi = ema if ema is not None else L.actor
    base = os.path.join(args.log_dir, f"ckpt_{it:06d}")
    meta = {"iteration": it, "wall_time": wall, "args": vars(args), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_tree(base, {"pi": flat(pi.parameters()), "meta": meta})
    state = {"pi": flat(pi.parameters()), "wm": flat(L.wm.parameters()), "fail": flat(L.fail.parameters()), "critic": flat(L.critic.parameters())}
    if ema is not None:
        state["pi_live"] = flat(L.actor.parameters())
    save_tree(os.path.join(args.log_dir, "last"), state | {"meta": meta})
    if args.task == PEN_TASK:
        _evaluate_pen(args, pi, None if ema is None else L.actor, env.step_counter, it, wall, meta, eval_csv, base)
        if not args.keep_all_ckpts:
            prune_checkpoints(args.log_dir, strict_best=False)
        return
    t = time.time()
    res = evaluate(pi, args.eval_envs, args.eval_steps, seed=0, level=1.0, exact_com=args.exact_com, task=args.task)
    # eval.csv in the humanoid layout (prune_checkpoints / time_to_target read norm_return, n_failed): "return" is goals
    # per world-minute, "failed" the drops per world-minute (fewer is better)
    with open(eval_csv, "a") as f:
        f.write(f"{it},{wall / 3600:.4f},{meta['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['goals_per_world_minute']:.4f},"
                f"{res['goals_per_world_minute']:.4f},{res['drops_per_world_minute']:.4f},,{res['goals_per_world_minute']:.4f},"
                f"{res['drops_per_world_minute']:.4f},{res['angle_rad_mean']:.4f}\n")  # fmt: skip
    json.dump(res, open(base + "_eval.json", "w"), indent=1)
    print(f"[eval] it {it}: {res['goals_per_world_minute']:.2f} goals and {res['drops_per_world_minute']:.2f} drops per world-minute, "
          f"angle {res['angle_rad_mean']:.3f} rad ({time.time() - t:.0f} s)", flush=True)  # fmt: skip
    if ema is not None:  # the live actor too, on the same worlds: what the average buys
        live = evaluate(L.actor, args.eval_envs, args.eval_steps, seed=0, level=1.0, exact_com=args.exact_com, task=args.task)
        path = os.path.join(args.log_dir, "eval_live.csv")
        new_file = not os.path.exists(path)
        with open(path, "a") as f:
            if new_file:
                f.write("iteration,goals_per_world_minute,drops_per_world_minute\n")
            f.write(f"{it},{live['goals_per_world_minute']:.4f},{live['drops_per_world_minute']:.4f}\n")
        print(f"[eval] it {it}, live actor: {live['goals_per_world_minute']:.2f} goals and {live['drops_per_world_minute']:.2f} drops "
              f"per world-minute", flush=True)  # fmt: skip
    if not args.keep_all_ckpts:
        prune_checkpoints(args.log_dir, strict_best=False)  # the best by goals, not the one with the fewest drops


DEXGO_CKPT_COLS = "iteration,train_wall_h,saved_at,sim_steps,tasks_unlocked,tasks_learned,widths\n"


def _save_dexgo(args, L, env, it: int, wall: float, ema=None, sim0: int = 0, resumed_from: list | None = None) -> None:
    """A DexGO checkpoint (spec ruling 5: checkpoints are evaluated after the run, supermimic_mlx.dex.dexgo.evaluate,
    and the headline is the training wall time of the first that meets the targets): ckpt_NNNNNN with the actor (the
    averaged one with --pi_ema) and last.* with the full learner state (+ the live actor as pi_live, and the four
    optimizers' states: --init_parts all resumes from it), both with the meta {iteration, wall_time (training seconds:
    checkpoint writes excluded; a resumed run's continues its checkpoint's), sim_steps (all worlds, a resumed run's
    from sim0 on), saved_at, args, curriculum (its state_dict: --init_parts curriculum restores it), and for a resumed
    run resumed_from (each resume: checkpoint, iteration, wall_time, sim_steps, at)}; with --keep_full_states also
    state_NNNNNN.*, last.*'s content kept for this checkpoint; a row of checkpoints.csv (the curriculum's unlocked and
    learned task counts and each task's width). No evaluation, no pruning."""
    pi = ema if ema is not None else L.actor
    cur = env.curriculum
    meta = {"iteration": it, "wall_time": wall, "sim_steps": sim0 + env.step_counter * args.num_envs,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "curriculum": cur.state_dict()}  # fmt: skip
    if resumed_from:
        meta["resumed_from"] = resumed_from
    save_tree(os.path.join(args.log_dir, f"ckpt_{it:06d}"), {"pi": flat(pi.parameters()), "meta": meta})
    state = {"pi": flat(pi.parameters()), "wm": flat(L.wm.parameters()), "fail": flat(L.fail.parameters()), "critic": flat(L.critic.parameters())}
    state |= {name: getattr(L, name).state for name in OPTIMIZERS}
    if ema is not None:
        state["pi_live"] = flat(L.actor.parameters())
    save_tree(os.path.join(args.log_dir, "last"), state | {"meta": meta})
    if args.keep_full_states:  # the same full state, kept for this checkpoint (a replay's --init_from DIR/state_NNNNNN)
        save_tree(os.path.join(args.log_dir, f"state_{it:06d}"), state | {"meta": meta})
    s = cur.summary()
    path = os.path.join(args.log_dir, "checkpoints.csv")
    new_file = not os.path.exists(path)
    with open(path, "a") as f:
        if new_file:
            f.write(DEXGO_CKPT_COLS)
        widths = " ".join(f"{t}:{w:g}" for t, w in s["widths"].items())
        f.write(f"{it},{wall / 3600:.6f},{meta['saved_at']},{meta['sim_steps']},{len(s['unlocked'])},{len(s['learned'])},"
                f"{widths}\n")  # fmt: skip
    print(f"[ckpt] it {it}: {wall / 3600:.3f} h of training, {len(s['unlocked'])} tasks unlocked, {len(s['learned'])} "
          f"learned", flush=True)  # fmt: skip


# eval.csv of the pen: the humanoid layout's columns (norm_return = clips completed per world-minute, n_failed =
# drops per world-minute: prune_checkpoints, tools/time_to_target.py), then the pen evaluator's metrics
PEN_EVAL_COLS = ("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed,"
                 "clips_per_world_minute,drops_per_world_minute,completed_frac,pos_err_cm,shaft_err_deg,reward_mean\n")


def _evaluate_pen(args, pi, live, common_step: int, it: int, wall: float, meta: dict, eval_csv: str, base: str) -> None:
    """A pen checkpoint's evaluation: upstream's protocol (pen.evaluate.evaluate_pen) in "trained" mode, at the
    curriculum of the run's common step; with --pi_ema the live actor too, on the same worlds (eval_live.csv)."""
    from .pen.evaluate import evaluate_pen

    t = time.time()
    kw = dict(num_envs=args.eval_envs, steps=args.eval_steps, seed=0, mode="trained", recipe=args.recipe,
              common_step=common_step)
    res = evaluate_pen(pi, **kw)
    c, d = res["goals_per_world_minute"], res["drops_per_world_minute"]
    with open(eval_csv, "a") as f:
        f.write(f"{it},{wall / 3600:.4f},{meta['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{c:.4f},{c:.4f},"
                f"{d:.4f},,{c:.4f},{d:.4f},{res['completed_frac']:.4f},{res['pos_err_cm']:.4f},"
                f"{res['shaft_err_deg']:.4f},{res['reward_mean']:.5f}\n")  # fmt: skip
    json.dump(res, open(base + "_eval.json", "w"), indent=1)
    print(f"[eval] it {it}: {c:.2f} clips completed and {d:.2f} drops per world-minute "
          f"({100 * res['completed_frac']:.0f} % completed), position error {res['pos_err_cm']:.2f} cm, shaft "
          f"{res['shaft_err_deg']:.1f} deg ({time.time() - t:.0f} s)", flush=True)  # fmt: skip
    if live is not None:
        lv = evaluate_pen(live, **kw)
        path = os.path.join(args.log_dir, "eval_live.csv")
        new_file = not os.path.exists(path)
        with open(path, "a") as f:
            if new_file:
                f.write("iteration,clips_per_world_minute,drops_per_world_minute\n")
            f.write(f"{it},{lv['goals_per_world_minute']:.4f},{lv['drops_per_world_minute']:.4f}\n")
        print(f"[eval] it {it}, live actor: {lv['goals_per_world_minute']:.2f} clips completed and "
              f"{lv['drops_per_world_minute']:.2f} drops per world-minute", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
