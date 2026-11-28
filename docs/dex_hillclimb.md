# MacMimic on the Wuji hand: hill-climb toward 30, then 25 minutes

The working log of the hand port, kept as it was written: every run, profile and dead end, newest sections last.
Scripts named "scratchpad ..." were one-off helpers and are not in the repository; the flags they used are.
Results: [RESULTS.md](../RESULTS.md#wuji-hand-in-hand-cube-reorientation).

Goal (2026-11-23): `--preset macmimic` on the Hand 2 reorient task reaches the released policy's numbers (13.6 / 14.0
goals and 1.7 / 2.5 drops per world-minute; reference evaluation: 64 worlds x 2,000 steps, seeds 0 / 1) within 30
minutes of training on the M4 Pro.

## Where it stands

| Recipe | Goals / world-min | Drops / world-min | Training time |
|---|---|---|---|
| Release (Dex-Supermimic, GPU) | 13.59 / 13.97 | 1.66 / 2.46 | 2.93 h |
| `macmimic` (policy batch 4,096), seed 0 | 16.03 / 15.84 | 1.43 / 1.52 | 2.94 h |
| `macmimic`, seed 1 | 13.85 / 13.29 | 1.24 / 1.64 | 2.96 h |
| **`macmimic25`, seed 0 (it 2,187)** | **14.98 / 15.02** | **1.24 / 1.41** | **25.0 min** |
| **`macmimic30`, mean of seeds 0-3** | **13.93 / 14.02** | **1.30 / 1.51** | **30.0 min** |
| `macmimic30`, seed 0 (it 2,258) | 15.45 / 15.75 | 1.34 / 1.52 | 30.0 min |
| `macmimic30`, seed 1 (it 2,260) | 15.23 / 14.86 | 1.29 / 1.57 | 30.0 min |
| `macmimic30`, seed 2 (it 2,256) | 10.73 / 11.65 | 1.17 / 1.48 | 30.0 min |
| `macmimic30`, seed 3 (it 2,257) | 14.30 / 13.83 | 1.41 / 1.48 | 30.0 min |

25 MINUTES (2026-11-26): `--preset macmimic25 --max_hours 0.41667` (macmimic30 + `--stagger_starts --fk_grad analytic`),
trained alone on the M4 Pro, seed 0: 2,187 iterations, 14.98 / 15.02 goals and 1.24 / 1.41 drops (110 % / 108 % of the
release's goals, 75 % / 57 % of its drops). One seed was run (judged enough for the release); seeds 1-3 not run.

GOAL MET (2026-11-25): `--preset macmimic30 --max_hours 0.5`, each seed trained alone on the M4 Pro, averages the
release's goals (102 % / 100 %) with fewer drops (78 % / 61 %). Seeds 0 and 1 beat the release on both evaluation
seeds and seed 3 on average (14.07 vs 13.78; 13.83 vs 13.97 on evaluation seed 1); seed 2 reaches ~80 % of it. Its recipe vs `macmimic`: a 768-wide world model fed the hand's points and their
signed distances in the cube's frame, cube-symmetry augmentation, policy batch 2,048, 6 world-model batches, action
noise 0.5, policy lr x4, policy EMA 0.99, the overlapped learner. (`macmimic` needed 2.9 h: 6x.)

## Time profile (M4 Pro, quiet GPU, 2026-11-23)

- One iteration of `macmimic`: ~1.23 s (0.81 it/s with the per-level kinematics below). The learner is almost all of
  it. The simulator's 2.5 steps of 1,024 worlds take ~66 ms (26 ms per step, normalizer updates 2 ms each).
- Earlier logs bill ~270 ms of every iteration to "collect": the policy update's backward pass, which MLX left
  pending until the next action needed the new actor weights (the iteration's `mx.eval` covered only the losses).
  Fixed: the sequential loop now evaluates the learner state at the end of the iteration.
- One imagined step at batch 4,096, forward + backward: 19.9 ms. World model 8.1 ms (~7 TFLOPS, compute-bound),
  hand kinematics with velocities ~5 ms (many small kernels), actor 1.7, failure head 1.1, reward / context /
  command / observation ~0.5 each. Under a shared GPU the world model looks free (width 512 = 1024): measure quiet.
- Rollout cost per imagined sample-step falls from batch 1,024 to 4,096 (launch-bound), then is roughly linear:
  no cheap larger batch.
- The critic fit was a third of the policy update: 5 epochs x 4 minibatches of 32,768 rows at batch 4,096 (the
  1,024 recipe used 8,192-row minibatches; the 4x batch made each critic step 4x as expensive, not more numerous).

## What worked (throughput; learning effect still to be measured where noted)

| Change | Effect | Evidence |
|---|---|---|
| Kinematics: one array per tree level (no growing concatenations), parents by slice | 5.3 -> 4.5 ms fwd+bwd, bit-identical | scratchpad fk_ab.py |
| Kinematics: hinge rotation folded into the parent frame (expanded Rodrigues, no stacked matrix) | 4.5 -> 3.5 ms; differs from the stacked form by float32 rounding (<= 1e-6) | fk_ab.py; tests/test_dex_mdp.py (incl. new per-body velocity test vs MuJoCo) |
| `--critic_rows 8192` (20 critic steps of 8,192 rows, the 1,024 recipe's critic) | 0.83 -> 1.12 it/s with `--overlap` | 150-iteration timing runs; learning: fast_lr1_s0 |
| `--horizon 16` on top | 1.12 -> 1.61 it/s | timing runs; learning: fast_lr1_s0 |
| `--overlap` presampling: the next job's batches drawn during the learner's run | hides ~27 ms of sampling per iteration; bit-identical weights (checked on a 6-iteration run, logging every iteration) once the logged hold-out loss draws from its own generator | scratchpad det_pre / det_nopre |

Learner job at `--horizon 16 --critic_rows 8192` (quiet GPU): 3 world-model updates 200 ms, rollout + actor update
270 ms, critic fit 112 ms (585 ms; the solo iteration is ~622 ms). The termination head's features now use the
positions-only kinematics and a cage counter shared with the reward (`ReorientTask.cage_counter`): identical
values, no measurable time (those branches run without gradients). Two GPU streams in one process (world-model
updates beside the policy update): 585 -> 575 ms, not worth the staleness; two processes side by side do gain ~20%
in total, from each one's CPU-side work filling the other's gaps.

## What did not work

| Change | Result |
|---|---|
| `--overlap` (learner thread + collection with the actor of i - 1) | 0.81 -> 0.83 it/s: only the 66 ms of real collection can hide. Kept on in the fast runs (more data per iteration becomes free) |

New flags (2026-11-23): `--pi_ema` (checkpoints evaluate the averaged actor; with it every checkpoint also scores
the live actor into eval_live.csv, so an averaged run measures what the average buys), `--pi_steps` (policy +
critic updates per iteration, fresh starts each), `--stop_after` (stop early on a full run's schedules).

## Learning results (quick evals: 64 worlds x 1,500 steps, goals / drops per world-minute)

| Iteration | baseline s0 | baseline s1 | fast (h16, critic 8k), 1x step | fast, 2x step |
|---|---|---|---|---|
| 1,000 | 0.06 / 0.53 | 0.00 / 0.16 | 0.03 / 0.12 | 0.00 / 0.22 |
| 1,500 | 0.34 / 0.28 | 0.06 / 0.03 | 0.00 / 0.00 | 0.00 / 0.09 |
| 2,000 | 2.62 / 2.03 | 0.28 / 0.72 | 0.00 / 0.16 | 0.00 / 0.28 (stopped) |

Horizon 16 + the 8,192-row critic delay the takeoff (no goals by iteration 2,000 in either run; the cube is also held
for shorter episodes from iteration ~600). The 2x actor step size changes nothing visible. Prior for the culprit:
horizon 16, since a goal pays its hold bonus only after 13 steps within the threshold. Split: crit8k_h32_s0.

By training time, policy batch 1,024 (mm_norm_s0) is ahead of 4,096 for the first 1.5 h (2.9 vs 2.6 / 0.3 goals at
0.73 h; 8.5 vs 5.4-5.8 at 1.46 h); 4,096 wins only later. At 0.5 h every recipe so far scores 0.2-0.5 goals: the
30-minute target is held back by a 2,000-3,000-iteration takeoff (holding the cube, no goals), not by the linear
phase after it. Diagnostic: `--init_from` a finished run's world model + termination head under a policy from
scratch (initwm_h32_s0, same config as crit8k_h32_s0): a takeoff within a few hundred iterations would make the
world model's learning the bottleneck.

Results (2026-11-23, late):
- fast (h16, critic 8k) never takes off: 0.00 goals at iteration 3,000 (angle error 1.78 rad vs 1.18 / 1.05 for the
  baseline seeds). The 8,192-row critic at h32 (crit8k_h32_s0) is on the baseline's track (1.62 rad at it 1,000 vs
  1.63 / 1.79): horizon 16 is the culprit, the critic cut is fine.
- A finished run's world model + termination head (initwm_h32_s0) does not speed the takeoff: 0.03 goals and 1.84
  rad at it 1,000 vs 0.06 and 1.62 from scratch. The world model's learning is not the bottleneck.
- Episode length rises by exactly 2.5 steps per iteration in every run until the 2,500-step time limit near it
  1,000: worlds start together, an episode cannot be longer than the time since their reset. The cube is held
  almost from the start; the slow part is turning it to goals. The eval's mean goal-angle error is the continuous
  progress measure (uniform random orientations: ~2.2 rad).
- The finished run's critic as well (initcrit_h32_s0: world model, termination head and critic): 1.57 rad at it
  1,000 vs 1.62 from scratch. Neither the world model nor the critic limits the takeoff: the actor's own
  optimization does. Corollary: the 3 world-model updates (a third of the learner job) can likely shrink, and the
  time go to the actor (wm1pi2_h32_s0: 1 world-model update + 2 policy steps, ~the same cost per iteration).
- The policy average (0.99) scores like the live actor through it 2,000 (it lags ~100 iterations of a
  fast-improving policy): any gain comes later.
- By training time, policy batch 1,024 progressed faster than 4,096 early (angle 1.25 vs 1.38 / 1.64 rad at 0.55 h).
  At the measured rates, the best recipe reaches 13.6 goals in ~1.8 h (iteration ~7,300 of crit8k_h32 at 0.89 s):
  30 minutes needs another ~3.6x, i.e. a qualitatively faster actor, not tuning at the margin.

## Why the actor is slow: heavy-tailed per-start gradients (2026-11-24)

Gradient study at crit8k_h32_s0's iteration-2,000 state (scratchpad grad_snr.py, tails.py; live actor + its world
model, termination head and critic; starts from mid-episode replay):
- Per-start actor gradients are extremely heavy-tailed: over 64 single starts, max / median norm 54 and the top 3
  carry 97% of the summed squared norm; over 32 chunks of 128 starts, the largest chunk carries 35% of the batch
  gradient's squared norm. A batch's gradient is set by a few chaotic imagined trajectories, which is why its noise
  barely falls with batch size (horizon 32 x 1,024 starts: rho 0.14 where 1/B scaling predicts 0.05).
- `--act_grad_clip k`: in the backward pass, each start's gradient at its action is clipped per imagined step to
  k x the batch median (identity forward). Signal fraction of one batch's gradient (mean cosine of independent
  draws), noise per imagined step nu, and the mean gradient's cosine with the unclipped mean:

  | Clip | rho | nu | vs unclipped mean |
  |---|---|---|---|
  | off | 0.51 | 1.24e5 | 1.00 |
  | 8x | 0.91 | 1.37e4 | 0.83 |
  | 4x | 0.93 | 1.04e4 | 0.76 |
  | 2x | 0.95 | 7.5e3 | 0.65 |
  | 1x | 0.97 | 4.8e3 | 0.53 |

  (The unclipped mean of 5 draws has signal fraction ~0.84 itself, so ~0.9 is the most any variant can show.)
- Other variance sources: imagination's observation noise is a share of it (no noise: 0.18 -> 0.30 with young
  starts); horizon 16 has the cleanest gradient (rho 0.40) and still fails, so its trouble is bias.
- Learning tests: clip4_h32_s0 (step size 1x), clip4lr4_h32_s0 (4x; a clean gradient should take a larger step).
  Controls: crit8k_h32_s0, lr2_h32_s0 (unclipped, 2x).
- Result: the 4x clip learns SLOWER (angle 2.09 rad at it 1,000 vs 1.62 unclipped; stopped). The unclipped 2x step
  size learns faster (1.49). Where the tail lives (256 single starts, tails_where.py): one start had 947x the median
  gradient norm and essentially all of the batch's squared norm, starting 1.98 rad from its goal (an exploding,
  uninformative trajectory); the next ones (4-15x) mostly start near the 0.2 rad success threshold (top 25: median
  0.35 rad vs 0.73 overall): the soft goal logic's informative gradient. A 4x clip removes both; 32x
  (clip32lr2_h32_s0, with the 2x step) should remove only the explosions.
- crit8k_h32_s0 at it 3,000: 2.34 / 2.81 goals (average / live), angle 1.04 rad: on the baseline's track in angle
  (1.18 / 1.05), a little below in goals (4.28 / 3.62).

Step size (2026-11-24, single seeds, angle rad / goals per world-min of the average):

| Iteration | crit8k_h32 (1x) | lr2_h32 (2x) | clip4lr4 (clip 4x, 4x) | clip32lr2 (clip 32x, 2x) |
|---|---|---|---|---|
| 1,000 | 1.62 / 0.06 | 1.49 / 0.06 | 1.79 / 0.06 | 1.80 / 0.03 |
| 1,500 | 1.39 / 0.16 | 1.37 / 1.41 | 1.01 / 0.69 | |
| 2,000 | 1.26 / 0.97 | 1.21 / 2.72 | | |
| 2,500 | 1.18 / 1.41 | 1.11 / 3.25 | | |

The 2x step without a clip is on baseline seed 0's track with the cheaper critic. The clipped gradient only pays off
with a larger step (clip 4x: 2.09 rad at it 1,000 with 1x, 1.79 with 4x, then the best angle at 1,500 of any run,
but goals lag and the live actor drops 3.3 per world-min). Control queued: lr4_h32_s0 (4x, no clip).

- clip4lr4_h32_s0 at it 2,000: 4.19 goals (live 3.34), angle 1.09 rad: the best at 2,000 of any run (baseline seed 0
  2.62; it reaches 4.12 only at 2,500). Drops are high: 3.84 / 4.31 per world-min (release 1.7 / 2.5).
- Candidate 30-minute recipe (small_s0): 1,024 starts (the clipped gradient is clean enough: nu ~1e4 gives rho ~0.76
  at 1,024 x 32), 4x clip, 4x step, 2 world-model updates (the world model is not the bottleneck), 8,192-row
  critic, overlap, average 0.99. Solo: 2.13 it/s (0.47 s), so 30 minutes = ~3,800 iterations; run to 4,000.

- At it 3,000 (average / live actor, goals and drops per world-min): clip4lr4 5.78 / 6.31 goals, 3.59 / 4.03 drops;
  lr2 (unclipped) 4.84 / 3.97 goals, 3.53 / 3.16 drops; baseline seeds 4.28 / 3.62 goals, 1.69 / 2.00 drops. Larger
  steps buy goals and cost drops (about 2x the baseline's). clip4lr4's goals grow more slowly from it 2,000
  (4.19, 5.12, 5.78 at 2,000 / 2,500 / 3,000).
- small_s0 (1,024 starts, clip 4x, step 4x, 2 world-model updates) at it 1,500: 1.48 rad, 0.03 goals: the baseline's
  per-iteration track, not clip4lr4's (1.01 rad), at half the cost per iteration (1,500 iterations = ~12 min solo vs
  33 min for the baseline). Projected to 30 min: ~5 goals.
- Next: clip4lr8_h32_s0 (8x step with the 4x clip): the step size has been the most consistent lever.

- The step size buys goals and costs drops, steeply (goals / drops per world-min of the average):
  clip4lr8 at it 1,500: 4.44 / 8.31 (live 4.16 / 10.25; the baseline reaches 4.4 goals at ~it 3,000); lr4
  (unclipped) at 2,000: 3.53 / 3.06; small_s0 at 3,500: 2.69 / 4.22 (stopped: it stalls near 3 goals with 4-8
  drops). Drops are now the obstacle. Suspects: the policy exploits the world model (imagined survival ~0.99 while
  real drops are frequent), and the evaluation's full-strength pushes, which training never reaches (the adaptive
  push level stays at its 0.05 floor).
- Tests: decay8_h32_s0 (8x step decayed by a cosine over the 3,000-iteration run to 10%: refine late),
  decay8fc3_h32_s0 (the same with `--failure_clip 0.3`, upstream 0.1: imagined failures cost more).

- **lr4_h32_s0 (4x step, no clip) is the best run**: at it 3,000, 7.62 goals and 2.91 drops (live 7.19 / 2.84), angle
  0.96 rad; goals accelerate (3.53 / 5.22 / 7.62 at 2,000 / 2,500 / 3,000). The clip at 4x hurt the same step size
  (5.78 goals, 3.59 drops): the step size was the lever, not the gradient's tail. Clipped 8x reached 5.97 / 5.12 at
  2,000 (stopped; the decay / failure-cap tests on the clipped recipe were dropped with it).
  If lr4's pace holds, 13.6 goals at ~it 4,300 = ~62 min solo (1.15 it/s at h32 x 4,096 with overlap + 8k critic).
- Solo speed with --overlap --critic_rows 8192 at h32: 1.15 it/s at 4,096 starts, 1.56 it/s at 2,048 (30 min =
  2,070 / 2,800 iterations).
- Next: lr8_h32_s0 (8x, unclipped), lr4b2k_h32_s0 (4x, 2,048 starts, to it 4,000), lr4_h32_s1 (seed 1).

At it 2,000 (average actor; angle rad / goals / drops per world-min; live actor's goals / drops in brackets):

| Run | Angle | Goals | Drops |
|---|---|---|---|
| lr4_h32_s0 (4x, 4,096 starts) | 1.02 | 3.53 | 3.06 |
| lr4_h32_s1 (seed 1) | 1.15 | 4.25 | 2.19 (2.97 / 2.16) |
| lr8_h32_s0 (8x) | 1.10 | 3.94 | 3.47 (3.38 / 3.75) |
| lr4b2k_h32_s0 (4x, 2,048 starts) | 1.10 | 4.47 | 2.00 (4.34 / 2.22) |

- The step size saturates at ~4x: 8x is within seed noise of 4x and drops more. Stopped (with lr4_h32_s1: the 4x
  recipe holds on seed 1).
- Half the starts (2,048) learns as well per iteration at 1.36x less time per iteration: the new base. At 1.56 it/s
  solo, 30 minutes = 2,800 iterations; extrapolating lr4_h32_s0's +2 goals per 500 iterations gives ~8 at 2,800.
  Still ~1.7x short.
- Next, on the 2,048-start base: pi2b2k_h32_s0 (`--pi_steps 2`: two policy + critic updates per iteration, about
  the 4,096-start iteration's cost: does the actor learn per update or per iteration of fresh data?) and
  utd2b2k_h32_s0 (`--utd 0.2`: 5 simulator steps per iteration instead of 2.5, hidden behind the learner by
  `--overlap`: does the real experience's pace limit the actor?).

Results (2026-11-24, morning; angle rad / goals / drops of the average):
- lr4b2k_h32_s0 plateaus after it 2,000: 4.47 / 4.66 / 5.97 / 5.72 / 6.38 goals at 2,000-4,000 (drops 2.0-3.4).
  4,096 starts gained +4.1 goals from 2,000 to 3,000. Late, the larger batch wins per wall-clock (~0.33 vs ~0.09
  goals per solo minute): the 2,048-start base holds only for the early phase.
- utd2b2k_h32_s0 (2x real data per iteration): 1.87 rad / 0.00 goals at it 1,000, 1.55 / 0.09 at 1,500, behind
  every run (world-model hold-out error lower: 1.13 vs 1.9). Stopped.
- pi2b2k_h32_s0 (2 policy updates per iteration) at it 1,000: 1.34 rad, 2.66 goals, 4.81 drops (live 1.69 / 4.88):
  the earliest goals of any run, but its angle is no better than one update's (lr4b2k 1.22 at 1,000) and goals are
  noisy across seeds near the takeoff (baseline seeds: 2.62 vs 0.28 at it 2,000). Judge early runs by the angle.
- Solo timing (150-iteration runs, quiet GPU, `--overlap --critic_rows 8192`, 4x step):

  | Config | it/s | 30 min = iterations |
  |---|---|---|
  | 2,048 starts, 1 / 2 / 3 policy updates | 1.55 / 0.93 / 0.67 | 2,790 / 1,670 / 1,200 |
  | 4,096 starts | 1.15 | 2,070 |
  | 4,096, world model 768 wide | 1.38 | 2,480 |
  | 4,096, world model 512 wide | 1.62 | 2,920 |
  | 4,096, 2 world-model updates + 2 critic epochs | 1.37 | 2,470 |

  One more policy update at 2,048 starts costs ~420 ms (rollout ~310, critic fit ~110). Per wall-clock, 2 updates
  is behind 1 at 18 min (1,000 vs ~1,670 iterations: 1.34 vs ~1.17 rad).
- The baseline's angle stops falling near 0.85-0.9 rad from it ~5,000 while goals go on rising 6 -> 16: late
  progress is faster goal-to-goal turns (each new goal starts ~2 rad away), which the mean angle does not show.
- pi2b2k_h32_s0 at it 1,500 (~27 min solo): 1.06 rad, 4.06 goals, 4.09 drops; lr4b2k at the same solo time (it
  2,500): 1.08 / 4.66 / 3.38. Two policy updates per iteration buy nothing per wall-clock. Stopped.
- New flag `--critic_lr_mult` (critic step size; upstream 1x): with the actor at 4x, the critic may lag the policy's
  values. Test crit4_h32_s0 (critic 4x, on lr4 x 4,096).
- Next: w512_h32_s0 (512-wide world model) and wm2c2_h32_s0 (2 world-model updates, 2 critic epochs), both lr4 x
  4,096 starts to it 3,000, vs lr4_h32_s0 (7.62 goals at 3,000).
- At it 1,000 (angle rad / goals): w512 1.54 / 0.06, wm2c2 1.40 / 0.12, vs the 4x recipe's seeds 1.43 / 0.09 and
  1.66 / 0.09 (lr8: 1.40): both inside the seed range so far.
- At it 2,000 (angle / goals / drops): w512 1.22 / 1.84 / 3.78 and wm2c2 1.42 / 2.41 / 7.72, vs the 4x recipe's
  seeds 1.02 / 3.53 / 3.06 and 1.15 / 4.25 / 2.19. The 512-wide world model is behind per iteration and at best
  even per wall-clock (it 2,000 = 20.6 min solo, where lr4 is at ~it 1,420: ~1.25 rad). Fewer world-model and
  critic updates regress (angle 1.40 -> 1.53 -> 1.42 from it 1,000, drops 7.7). Both stopped.
- **The critic's step size is a lever**: crit4_h32_s0 (critic 4x) at it 1,000: 1.16 rad, 0.53 goals (live 0.72 /
  1.75), the best angle at 1,000 of any 4,096-start run (1.40-1.66). With wm2c2's regression (2 critic epochs
  instead of 5), the critic lags the 4x actor. Next: crit8_h32_s0 (critic 8x) and crit4b2k_h32_s0 (critic 4x at
  2,048 starts: was the 2,048-start plateau the critic's?).
- At it 2,000: crit4 1.04 rad / 4.78 goals / 2.84 drops (live 4.53 / 1.69), vs the 4x recipe's seeds 1.02 / 3.53 /
  3.06 and 1.15 / 4.25 / 2.19: its lead at it 1,000 did not widen. At it 1,000: crit8 1.56 rad, crit4b2k 1.25
  (lr4b2k: 1.22). Across seeds and settings the angle at it 1,000 spans 1.16-1.66 rad: single-seed differences
  there are mostly noise. crit8 stopped; crit4 (to 3,000) and crit4b2k go on.
- New flag `--imag_obs_noise {full,no_outliers,off}`: the observation corruption in imagination (the simulator keeps
  all of it). The 2 % cube outliers (a random position or orientation fed to the actor) are a candidate source of the
  chaotic imagined trajectories behind the heavy-tailed gradients; the study measured the noise as a large share of
  the gradient's variance (signal fraction 0.18 -> 0.30 without it). Tests on the critic-4x recipe: noout_h32_s0
  (no outliers), noobs_h32_s0 (none; risks robustness to the real outliers).
- crit4_h32_s0 at it 2,500 / 3,000: 6.44 / 6.34 goals, 2.91 / 2.38 drops (live 6.06 / 1.81 at 3,000), vs lr4_h32_s0
  5.22 / 7.62: the critic's step size is not a lever (crit4b2k stopped at it 1,950: 1.23 rad / 2.44 goals at 1,500,
  no sign of lifting the 2,048-start plateau). Every 4,096-start variant at the 4x step lands at 6-7.6 goals by it
  3,000.
- The 2,048-start plateau looks noise-limited, where an annealed step size usually pays; and every run so far used
  the 8,000-iteration schedules. r30b2k_s0 is the 30-minute candidate on its own schedules: 2,048 starts, actor 4x,
  `--iterations 2790` (30 min solo at 1.55 it/s), all step sizes on a cosine to 10% by the end
  (`--lr_decay_iters 2790 --lr_final_ratio 0.1`).
- Imagination's observation noise (critic-4x recipe; angle / goals / drops of the average):
  noout_h32_s0 (no outliers) 1.17 / 0.81 / 2.38 at it 1,000, 0.94 / 1.94 / 2.31 at 1,500 (the best angle at 1,500 of
  any run), 0.96 / 4.34 / 2.75 at 2,000: the cube is held closer to its goal, but goals are on the others' track
  (3.5-4.8 at 2,000). noobs_h32_s0 (no noise) 1.38 / 0.22 at 1,000, 1.33 / 2.19 / 5.69 at 1,500, live actor 8.47
  drops: without the noise in imagination the policy is not robust to the simulator's. Stopped.
- The quick eval (64 worlds x 30 s = 32 world-minutes) counts 60-100 goals near it 1,500: +-9 of counting noise
  alone, ~0.3 goals per world-min, on top of seed noise.
- r30b2k_s0 at it 1,500: 1.23 / 3.09 / 3.19, the same as lr4b2k (1.21 / 3.12 / 3.19): the decay (2x left at it
  1,500) changes nothing yet. Its sibling r30b4k_s0: 4,096 starts, `--iterations 2070` (30 min solo at 1.15 it/s),
  the same decay.
- New flags for the actor's optimizer: `--pi_beta1` (Adam momentum; 0.9 upstream) and `--pi_muon_scale` (with
  `--pi_opt muon`: the hidden matrices' update RMS per unit step size, so Muon's step can be set apart from the Adam
  layers'; `MuonAdam(muon_scale=0.2)` keeps the humanoid trainer unchanged). Muon orthogonalizes each update: a
  rank-1 spike from one exploding imagined trajectory gets no more weight than any other direction.
- **r30b2k_s0 (the 30-minute schedule with decayed step sizes) is worse**: 2.88 / 3.22 / 2.50 goals at it 2,000 /
  2,500 / 2,790 (angle 1.13 / 1.12 / 1.18, drops 2.5 / 2.3 / 2.1) vs lr4b2k's 4.47 / 4.66 / ~5.5 undecayed: the
  step size is the lever both ways (the run's other changes, the schedules tied to `--iterations`, only move the push
  ramp, which the adaptive level keeps near its floor). r30b4k_s0 (same decay, 4,096) stopped at it 950.
- noout_h32_s0 at it 2,500 / 3,000: 5.97 / 6.34 goals, 3.22 / 3.22 drops (crit4: 6.44 / 6.34): no gain.
- Next: r30b4knd_s0 (4,096 starts, the 30-minute schedule `--iterations 2070`, no decay: the real candidate),
  muonpi_h32_s0 (Muon actor, `--pi_muon_scale 1.0`, Adam layers at 4x), clip4lr8fc3_h32_s0 (the clipped 8x step,
  the most goals at it 2,000 of any run: 5.97 with 5.12 drops, with `--failure_clip 0.3`: imagined drops cost more).
- At it 1,000 (angle / goals / drops): r30b4knd 1.42 / 0.25 / 0.50 (lr4_h32_s0: 1.43 / 0.09 / 0.25: the compressed
  schedules change nothing yet); muonpi 1.32 / 2.09 / 4.22 (an early takeoff, like pi2b2k's); clip4lr8fc3 identical
  to clip4lr8 to every digit (1.65 / 0.03 / 0.22, live actor too): the cap is min(p_fail, cap), and the termination
  head never predicted p_fail > 0.1 in imagination through it 1,000, while real drops happen. Imagination is
  optimistic about drops for a reason the cap cannot reach: the head itself.
- Training never sees the evaluation's push strength: the adaptive push level stays at its 0.05 floor for all
  8,000 iterations even in the full baseline (mm_pib4096_s0: 0.05-0.13), while the evaluation runs at level 1.0.
- **The 30-minute candidate on its own schedule (r30b4knd_s0: 4,096 starts, 4x actor, `--iterations 2070`) ends at
  4.06 goals and 2.47 drops** (live 5.22 / 3.03; angle 1.02), tracking lr4_h32_s0 (3.53 at 2,000). That is where 30
  minutes stands: ~3.4x short of 13.6 in goals, drops at the release's level.
- muonpi_h32_s0 at it 2,000: 1.04 / 3.69 / 3.47, Adam's track (no gain). Stopped.
- clip4lr8fc3 stays identical to clip4lr8 at it 2,000 (5.97 / 5.12) though real drops run at 5-8 per world-min: one
  imagined step's termination probability never exceeds 0.1 (a drop builds over 25 steps outside the cage, which
  the cage penalty prices step by step). Left running to 3,000 as clip4lr8's continuation (stopped at 2,000 before).
- Next: clip4lr8_h32_s1 (is the clipped 8x step's lead in goals real?), clip4lr16_h32_s0 (the clip raised one
  batch's signal fraction 0.51 -> 0.93, so it may carry a larger step).
- New flag `--pi_lam` (default 1: upstream's objective, unchanged code path): below 1 the actor maximizes the
  lambda-return of the critic's targets (`learner.lambda_return`), so its gradient flows through the critic's value
  at every imagined step and an imagined step t of a long chain weighs (gamma lam)^t: a smooth alternative to a short
  horizon (horizon 16 failed on bias) against the chaotic long chains behind the heavy tail. Tests:
  tests/test_dex_actor_objective.py (lambda 1 = the old objective; closed form; a finite gradient through a rollout).
  Test queued: pilam95_h32_s0 (lambda 0.95, the critic's; lr4 x 4,096).
- clip4lr8 continued (as clip4lr8fc3, still identical): 5.97 / 5.56 / 6.44 goals at it 2,000 / 2,500 / 3,000, drops
  5.1 / 5.1 / 4.5: a lead at 2,000 (the 30-minute candidate has 4.06 at 2,070), not a better late phase.
- Nearly every recipe flattens near 6 goals by it 3,000 (lr4b2k 6.38 at 4,000; crit4, noout 6.34; clip4lr8 6.44;
  clip4lr4 5.78; lr4_h32_s0 7.62 the exception), while the 1x baseline accelerates late (+1.6 goals per 1,000
  iterations to it 4,000, +2.7 to 8,000) and its world model's hold-out error falls all run long (2.33 / 1.36 / 0.82
  at 2,000 / 4,000 / 8,000; lr4: 1.19 at 3,000). Hypothesis: past the takeoff the world model limits, and it improves
  with total data, which a faster actor does not speed. The earlier pretrained-world-model test ran at the 1x step and
  stopped at it 1,500, before any goals. Diagnostic: initwm4_h32_s0 (the finished baseline's world model and
  termination head under a fresh 4x actor, to it 3,000). clip4lr16 stopped at its start (drops).
- RESULT initwm4_h32_s0: 0.53 / 8.75 goals at it 1,000 / 1,500, drops 0.22 / 1.56 (lr4_h32_s0: 0.09 / 2.72, drops
  4.47; at 3,000 7.62). With a 4x actor the world model IS the limit: a finished run's world model gives more goals at
  it 1,500 than any recipe reached by 3,000, with release-level drops. (At the 1x step it had not mattered: the
  actor was the bottleneck then.) Its hold-out error rises 0.21 -> 0.89 by it 1,500 as the policy reaches new states.
- RESULT pilam95_h32_s0: 0.09 goals at it 1,500 (angle 1.58 rad), well behind lr4 (2.72): the lambda objective slows
  learning; stopped.
- RESULT clip4lr8_h32_s1: 5.03 / 7.84 goals at it 2,000 / 2,500, drops 4.66 / 4.72 (seed 0: 5.97 / 5.56): the clipped
  8x step's lead over lr4 (3.53 / 4.25 at 2,000) holds on both seeds; its drops are ~2x lr4's. At it 3,000:
  8.47 goals / 3.72 drops, angle 0.92 (live 7.53 / 3.53), the best seed-1 run at 3,000 (seed 0: 6.44 / 4.47).
- World-model generalization: the training loss (8-step open loop, per-dimension normalized) is 0.06-0.18, the
  hold-out 1.2-2.4, a 10-20x gap in every fresh run. The hold-out set is 10 % of the worlds, and each world's
  randomized physics (the simulator context xi) is drawn once at startup: the world model sees 922 physics instances
  all run and must generalize to unseen ones (as must the policy at eval, on fresh worlds). Hypothesis: more worlds
  (more physics instances and 2x the data per iteration, collection hidden behind the learner) close the gap. Test:
  nenv2k_lr4_s0 (2,048 worlds, lr4 x 4,096 starts) vs lr4_h32_s0 / s1.
- RESULT initwm4_h32_s0 continued: 13.50 goals / 1.19 drops at it 2,000 (the release: 13.59 / 1.66), 17.03 / 1.06 at
  2,500 (live 15.78 / 0.69). With the right world model and termination head, the 4x actor reaches the release in
  2,000 iterations, ~29 min solo at 1.15 it/s: the 30-minute target is reachable on the actor side. Stopped at 2,600.
  But its hold-out error at 2,000 (0.97) is only ~2x below the fresh runs' (1.6 / 1.9), which fluctuate 1.2-2.4:
  the 8-step hold-out does not measure what the pretrained parts give. Diagnostic: initwmonly4_s0 (the world model
  alone) vs initfail4_s0 (the termination head alone), lr4 x 4,096, to it 2,000.
- nenv4k_lr4_s0 (4,096 worlds, 1,000-step buffer ~12 GB) drove the shared Mac into swap (3.5 of 4 GB, collection
  3.3 s per iteration); stopped at it 450. 4,096 worlds needs a shorter buffer (500 steps) or a leaner record.
- nenv2k_lr4_s0 at it 1,000: 0.09 goals, angle 1.35 rad, hold-out 1.58 (lr4 s0 / s1: 1.43 / 1.66 rad, 2.03 / 1.19):
  no clear difference yet. Later: 1.88 / 2.38 / 3.06 goals at 1,500 / 2,000 / 2,500 (lr4_h32_s0: 2.72 / 3.53 /
  5.22), drops 5.6 / 3.8 / 4.8: 2,048 worlds do not help (and cost time); stopped at 2,500.
- BUG FOUND (2026-11-24): initwmonly4_s0 (world model only) reproduced initwm4 (world model + termination head)
  BIT FOR BIT, and initfail4_s0 (head only) reproduced the fresh lr4_h32_s0 bit for bit, like the earlier
  failure-cap test (a no-op). Cause: `Learner.use_fail`, the head's switch in imagination (0 -> 1 after the failure
  warm-up), was an array attribute outside the compiled policy update's inputs; mx.compile froze it at its first trace,
  taken before the switch, so EVERY compiled run (all of the above, the 2.9 h macmimic result and the "faithful"
  dexsupermimic runs) imagined without the termination head. Reproduced by tests/test_dex_fail_switch.py (compiled
  imagined survival 1.0 vs 0.656 eager); fixed by holding the switch in a dict among the compiled updates' input
  trees (`Learner._flags`, behind the `use_fail` property). The old behaviour is `--failure_warmup_iters` >=
  `--iterations`. So the 8.75 / 13.50 goals of initwm4 came from the world model alone.
- Head-on tests (fixed code): head_lr4_s0 / s1 (vs lr4_h32_s0 / s1), head_clip4lr8_s0 (vs clip4lr8_h32_s0).
  Check in the trainer: head_lr4_s0's log matches lr4_h32_s0 up to the switch (imagined survival 0.997 / 0.994 at
  it 250 / 300 in both), then 0.986 / 0.983 at 350 / 400 vs 0.993: the trained head now enters imagination; it
  predicts small failure probabilities on these states.
- Why the pretrained world model wins: it is 10x more accurate from the start, on the same early data (training loss
  0.014 vs 0.135 at it 250, hold-out 0.21 vs 2.1), and a fresh one's training loss stays at 0.08-0.18 through it
  2,000 (the baseline reaches 0.06 only by 8,000): the fresh world model is under-trained, not short of coverage.
  Levers: its step size (Muon x 8 now; x 16 costs nothing) and its updates per iteration (3 = ~200 ms of the 870 ms
  solo iteration; 6 -> ~1,070 ms, 1,680 iterations in 30 min). Tests (head on, lr4 x 4,096): head_wmlr16_s0
  (`--wm_lr_mult 16`), head_wmb6_s0 (`--wm_batches 6`), vs head_lr4_s0.
- Memory: a run's footprint is 8-10 GB (top's MEM: the replay buffer plus MLX's GPU buffers in unified memory; ps
  RSS shows only ~4.4 GB). Five runs pushed the 48 GB Mac to 9 % free and 6.9 GB of swap: at most 3 runs at a time.
  head_clip4lr8_s0 and head_lr4_s1 stopped at it ~450 to make room; rerun them later.
- head_lr4_s0 at it 1,000: angle 1.09 rad, 0.69 goals, 0.91 drops (head off, lr4_h32_s0: 1.43 / 0.09 / 0.25; best
  earlier 4,096-start fresh run crit4 1.16; initwm4 1.07). One seed, but the best fresh angle at 1,000 yet.
- World-model levers at it 500 (training / hold-out loss): wm_lr_mult 16 0.076 / 1.73, wm_batches 6 0.093 / 1.40,
  head_lr4_s0 0.084 / 1.24 (the pretrained world model: ~0.014 / 0.21 at the same point). wm_batches 6 fits lower
  at it 200-300 (0.06 vs 0.18-0.25), not at 500; angles at 500: 2.05 / 1.88 vs 2.02. No clear world-model gain yet.
  head_wmlr16_s0 stopped at it ~550 (no gain in fit, the worst hold-out) for head_lr4_s1 (the head's 2nd seed).
- RESULT head_lr4_s0 at it 1,500: 1.075 rad, 3.25 goals, 2.59 drops (head off: 1.23 / 2.72 / 4.47; live 3.06 /
  2.22): the working head cuts drops ~40 % and helps the angle, but the gap to the pretrained world model (8.75 goals)
  stays. head_wmb6_s0's training loss at it 900 (0.098) is no lower than the control's (0.136 at 1,000, 0.084 at 500):
  2x the world-model updates does not fit the buffer better, so the pretrained model's edge is not update count alone.
- RESULT head_lr4_s0 at it 2,000: 0.98 rad, 5.00 goals, 2.31 drops (head off: 1.02 / 3.53 / 3.06; live 3.88 / 2.84):
  the best fresh lr4 run at 2,000 (~29 min solo), still 2.7x short of 13.6. Stopped there. head_lr4_s1 at 1,000: 1.33
  rad / 0.16 goals (head off: 1.66 / 0.09). head_wmb6_s0 at 1,000: 1.14 rad / 1.28 goals / 0.81 drops vs head_lr4_s0
  1.09 / 0.69 / 0.91: level within noise, at +~200 ms per iteration.
- RESULT head_wmb6_s0 (2x world-model updates, head on): 1.28 / 4.16 / 7.97 goals at it 1,000 / 1,500 / 2,000, drops
  0.81 / 1.78 / 2.34 (control head_lr4_s0: 0.69 / 3.25 / 5.00, drops 0.91 / 2.59 / 2.31): world-model updates DO pay
  per iteration (+60 % goals at 2,000), at ~+200 ms per iteration. head_lr4_s1 at 1,500 / 2,000: 3.25 / 4.06 goals,
  2.06 / 3.50 drops (head off: 2.44 / 4.25, 2.22 / 2.19): the head's goal gain is within seed noise.
- initwm3k_s0 at it 1,000: 1.16 rad / 0.22 goals (initwm4: 1.07 / 0.53; fresh 1.09-1.66 / 0.09-0.69); its
  training / hold-out loss 0.034 / 0.42 (initwm4 0.027 / 0.39, fresh ~0.14 / 1.8).
- Next: pay for world-model updates with the actor's batch: b2k_wmb6_s0 (2,048 starts, 6 updates: about the base
  iteration's cost) and b2k_wmb9_s0 (2,048, 9 updates), head on. Solo timing of the four configs: scratchpad
  timing2.sh (the three runs paused meanwhile).
- Solo timing (head on, 150 iterations, quiet GPU): 4,096 starts x 3 / 6 world-model updates 1.153 / 0.934 it/s
  (2,075 / 1,681 iterations in 30 min); 2,048 x 6 / 9: 1.184 / 0.957 (2,131 / 1,722). One world-model update = 68 ms.
  At 30 min, 4,096 x 6 (~5.5 goals at 1,680, interpolated) ~ 4,096 x 3 (~5.2 at 2,075): even. 2,048 x 6 is the
  base's cost with 2x the world-model updates. Next idea: smaller world-model batches, more of them (1,024 x 6
  ~ the cost of 2,048 x 3).
- RESULT initwm3k_s0 (lr4_h32_s0's 3,000-iteration world model, fresh 4x actor, head off): 1.075 rad, 4.22 goals,
  2.09 drops at it 1,500 (initwm4, the 8,000-iteration model: 0.98 / 8.75 / 1.56; fresh lr4 1.23 / 2.72 / 4.47).
  Half of the 8,000-iteration model's gain; its losses rise faster as the new actor moves (training / hold-out 0.018
  / 0.28 -> 0.091 / 1.33 by 1,500; initwm4 0.014 / 0.21 -> 0.064 / 0.89). World-model quality keeps growing to 8,000
  iterations (24k updates, ~20M transitions): no short warm start closes the gap; the 30 minutes must hold more
  world-model updates (and/or more transitions). Stopped at 1,550.
- Test: wmb1k6_s0 (4,096 starts, world-model batch 1,024 x 6 updates: the samples of 2,048 x 3, 2x the steps) vs
  head_lr4_s0 (2,048 x 3) and head_wmb6_s0 (2,048 x 6): updates or samples?
- RESULTS at it 1,500 (angle / goals / drops; head on unless noted): 4,096 x 3 updates 1.075 / 3.25 / 2.59;
  4,096 x 6 1.153 / 4.16 / 1.78; 2,048 x 3 (lr4b2k, head off) 1.205 / 3.12 / 3.19; 2,048 x 6 1.101 / 3.78 / 2.69;
  2,048 x 9 1.004 / 4.38 / 2.84 (the best fresh angle at 1,500). wmb1k6 (1,024 x 6) at 1,000: 1.341 / 1.09 / 3.12
  vs 1.093 / 0.69 / 0.91: more, smaller world-model batches do not help: what pays is world-model samples x updates,
  i.e. its gradient compute. These levers are worth 20-50 %; 30 minutes needs ~2.5x.
- World-model update profile (quiet GPU, 2,048 x 8 window, 1024^3, bf16, Muon): 68.9 ms; the world-model loss + step
  alone 57.1 ms; the termination head's features + its update ~12 ms (scratchpad prof_wm.py).
- Per-group open-loop errors on 512 fresh worlds (scratchpad wm_err.py; RMS at step 1 | 8): on the 8,000-iteration
  policy's data the 8,000-iteration world model beats every fresh one by 20-40 % in EVERY group (q 0.0089 vs
  0.0126-0.0138 rad; cube rotation 0.060 vs 0.082-0.088 rad, cube w 2.30 vs 2.57-2.93 rad/s at step 1); on the
  2,000-iteration head_lr4_s0 policy's data, that run's own world model is the best (q 0.0107, cube rotation 0.077)
  and the 8,000-iteration model the worst. Each world model fits the states of its own policy; the pretrained
  model's edge is knowing the states a good policy reaches, which a fresh run's model can learn only once its actor
  goes there. No single group to reweight. All models predict the cube's angular velocity poorly (2.3-2.9 rad/s RMS
  after one step).
- wmb1k6_s0 stopped at it 1,350 (answered). Next: b2k_wmb6_clip8_s0 (2,048 starts, 6 world-model updates, the
  clipped 8x actor step, head on): the best actor recipe per iteration (clip4lr8: 5.97 / 5.03 goals at 2,000 on two
  seeds, head off) on the budget that buys 2x the world-model compute at the base's iteration cost.
- RESULTS at it 2,000 (angle / goals / drops, head on): 4,096 x 3 0.980 / 5.00 / 2.31; 4,096 x 6 1.058 / 7.97 / 2.34;
  2,048 x 6 0.988 / 7.25 / 2.31 (live 5.59 / 2.78); 2,048 x 9 0.944 / 5.22 / 1.94. At 1.184 it/s solo, b2k_wmb6's
  2,000 iterations are ~28 min: 7.25 goals inside the budget (was ~5.0), 1.9x short of 13.6. NEW BASE: --pi_batch 2048
  --wm_batches 6 (head on, lr4, --overlap --critic_rows 8192 --pi_ema 0.99). 2,048 x 9 behind 2,048 x 6 at 2,000
  despite the better angle at 1,500: goals at this stage carry +-1-2 of noise; seeds next.
- Next: b2k_wmb6_s1 (the base's 2nd seed), b2k_wmb6_nenv2k_s0 (2,048 worlds: does 2x the world-model compute now
  want more data? it gave nothing at 3 updates), b2k_wmb6_clip8_s0 (running).
- The world model MEMORIZES its buffer (scratchpad wm_gap.py: rebuild a run's simulator with its seed, so the same
  per-world physics and replay split, collect new transitions with the run's own policy, score the run's world model
  with the training loss): head_lr4_s0's training batches 0.10, new transitions of the TRAINING worlds 1.62 (2.64
  with training's 25 % failure windows), of the held-out worlds 1.68. So the logged hold-out measures
  generalization to new trajectories, not to unseen physics (more physics diversity is not the lever). Each
  transition is reused ~20 (3 updates) to ~40 (6 updates) times over its 400 iterations in the buffer.
  8,000-iteration world model: 0.057 / 0.93 / 0.93 (generalizes 1.8x better); head_wmb6_s0: 0.080 / 1.66 / 1.79 (2x
  the updates helped the policy without generalizing better on its own policy's data).
- New flag `--wm_wd` (default 0, upstream: none): torch.optim.Muon's decoupled weight decay on the world model's
  hidden matrices, p <- p (1 - lr wd) with lr including --wm_lr_mult (1.6e-3 here: wd 0.1 = 1.6e-4 per update).
  MuonAdam(weight_decay=...) in optim.py, shared with the humanoid trainer (default 0: bit-identical path). Test:
  tests/test_optim.py::test_weight_decay_is_decoupled_and_on_the_muon_matrices_only.
- RESULT b2k_wmb6_clip8_s0 at it 1,500: 1.235 rad, 3.88 goals, 6.03 drops (base b2k_wmb6_s0: 1.101 / 3.78 / 2.69):
  the clipped 8x step adds drops, not goals, on the new base; stopped.
- At it 1,000: b2k_wmb6_s1 1.344 rad / 0.28 goals (seed 0: 1.275 / 0.31); b2k_wmb6_nenv2k_s0 1.270 / 0.19, its
  hold-out 1.45 vs the base's 1.81 (2,048 worlds: slightly better generalization so far).
- Tests running on the base: b2k_wmb6_wd01_s0 (--wm_wd 0.1), b2k_wmb6_buf2k_s0 (--buffer_steps 2000: half the
  reuse per transition, older data kept; no compute cost), b2k_wmb6_nenv2k_s0, b2k_wmb6_s1.
- b2k_wmb6_wd01_s0 at it 1,000: 1.298 rad / 0.12 goals, training / hold-out 0.090 / 1.73 (base 1.275 / 0.31, 0.098
  / 1.81): decay 0.1 hardly changes the fit (its training loss is not higher): a weak regularizer at this strength.
- RESULTS at it 1,500 (angle / goals / drops): base b2k_wmb6 s0 1.101 / 3.78 / 2.69, s1 1.226 / 1.28 / 1.22 (seed
  noise: 2.5 goals); 2,048 worlds 1.132 / 3.41 / 3.28; wd 0.1 1.187 / 3.50 / 2.38 (stopped). Nothing beats the base.
- New flag `--wm_cube_sym` (default off): each world-model training window relabels the cube's body axes by one of
  its 24 rotations (R -> R S in the start state and every target; `learner.cube_rotations`, `relabel_cube`). Valid
  because the cube is one box geom (half-size 27 mm on every axis), isotropic inertia (5.832e-5 x 3), one friction;
  its position and velocities are palm-frame (unchanged), the 32 contact labels are hand-side; only the hidden +-3 mm
  COM offset breaks the symmetry. The termination head's predicted features undo the relabeling (goals name faces),
  its true features use the recorded states. Each window stands for 24, aimed at the cube rotation / angular
  velocity errors that dominate. Tests: tests/test_dex_cube_sym.py (the group; only the rotation increment turns,
  by S^T; S = I leaves loss and head features unchanged). Run: b2k_wmb6_sym_s0 (replaces wd01).
- RESULT b2k_wmb6_sym_s0 at it 1,000: 1.157 rad, 0.50 goals, 0.38 drops (base s0 / s1: 1.275 / 1.344 rad, 0.31 /
  0.28 goals): the best fresh 2,048-start angle at 1,000. Its (unaugmented) hold-out is 10-28 % below the base's at
  every point (250 / 500 / 750 / 1,000: 1.30 / 1.01 / 1.35 / 1.64 vs 1.75 / 1.37 / 1.90 / 1.81): the first world-model
  change that generalizes better.
- RESULTS: buffer_steps 2000 at 1,500: 1.209 / 2.69 / 3.22 (base 1.101 / 3.78 / 2.69): no gain, stopped. 2,048 worlds
  at 2,000 / 2,500: 4.56 / 7.66 goals (base s0 7.25, s1 4.66 / 7.19): no gain, stopped. Base s1 at 2,000 / 2,500: 4.66
  / 7.19 goals, 1.88 / 2.34 drops: the base's two seeds give 7.25 / 4.66 at it 2,000 (~28 min solo), mean ~6.
- RESULT b2k_wmb6_sym_s0 at it 1,500: 1.017 rad, 5.62 goals, 1.47 drops (live 4.09 / 1.59) vs base s0 / s1 1.101 /
  1.226 rad, 3.78 / 1.28 goals, 2.69 / 1.22 drops: the best fresh run at 1,500, drops at the release's level.
- b2k_wmb6_sym_s0 at it 2,000: 0.959 rad, 7.00 goals, 2.75 drops (base s0 0.988 / 7.25 / 2.31): the lead at 1,500
  is gone at 2,000 (eval noise +-1-2 goals). Stopped. b2k_wmb6_sym_s1 at 1,000: 1.344 rad / 0.28 goals (by
  coincidence the base s1's numbers too; the runs differ: live 0.59 vs 0.16 goals, hold-out 1.74 vs 2.06).
  b2k_wmb9_sym_s0 at 1,000: 1.124 / 0.25.
- World-model hold-out tracks its update count, wherever the updates come from: the 2.9 h run 2.33 / 1.36 / 0.82
  at 6k / 12k / 24k updates (its iterations 2,000 / 4,000 / 8,000); b2k_wmb6 1.67 at 12k (iteration 2,000). Within
  30 min the lever left is what each update learns: b2k_wmb6_sym_wmlr16_s0 (world-model step x 16; the earlier
  x 16 run was stopped at it 550, before any learning signal).
- RESULTS at it 1,500: b2k_wmb6_sym_s1 1.115 rad / 4.59 goals / 2.78 drops (base s1 1.226 / 1.28 / 1.22); with s0
  (5.62 vs 3.78) the symmetry leads at 1,500 on both seeds (mean 5.1 vs 2.5 goals). b2k_wmb9_sym_s0 1.243 / 4.44 /
  2.72: 9 updates no better than 6 (stopped). b2k_wmb6_sym_wmlr16_s0 at 500: hold-out 1.08 (sym 1.01): no sign yet.
- Training timeline (b2k_wmb6_sym_s0's train_log): episodes lengthen to the time limit by it ~1,000 (2,500 simulator
  steps after the common start, ep_len 2,439, drop fraction 0.04), the first goals at ~700-900; after the first
  wave of timeouts the reward turns negative and drops dominate for ~300 iterations (1,100-1,400).
- What the 8-step world-model loss is made of (scratchpad wm_norm_err.py; normalized squared error on new
  transitions of the run's training worlds): cube rotation 51 %, cube position 19 %, cube w 12 %, v 7 %, hand q / qd
  11 %; the error grows 10x from step 1 to 8 (0.28 -> 2.7): open-loop drift of where the cube goes. The 8,000-iteration
  model: the same shares at half the error (0.15 -> 1.45).
- A MISSING INPUT: the world model's inputs are (x, xi, disturbance, u): palm-frame states with no palm orientation,
  yet the hand's mount pitch is drawn per episode (U(-0.4, 0.1) rad about world Y), so gravity's direction in the palm
  frame changes per episode and the world model cannot see it (it can memorize training trajectories, not
  generalize). The critic's and head's contexts carry rot6d(palm_R); upstream's world model does not. New flag
  `--wm_gravity` (default off): palm_R^T (0, 0, -1) as 3 more world-model inputs (`learner.gravity_in_palm`); tests:
  tests/test_dex_wm_gravity.py. Runs: b2k_wmb6_sym_grav_s0, b2k_wmb6_grav_s0 (gravity alone).
- RESULTS at it 2,000: b2k_wmb6_sym_s1 1.042 rad / 5.47 goals / 3.31 drops (base s1 1.001 / 4.66 / 1.88); with s0
  (7.00 vs 7.25) the symmetry gives 6.24 vs 5.96 goals (2-seed means) at ~28 min: it speeds the middle phase (1,500:
  5.1 vs 2.5) and ends level; from 1,500 to 2,000 it gains +0.9 / +1.4 goals vs the base's +3.4 / +3.5 (maybe the
  augmentation blurs the hidden per-world COM effects that precise turning needs). Not adopted yet.
  b2k_wmb6_sym_wmlr16_s0 at 1,000: 1.236 rad / 0.19 goals (sym 1.157 / 0.50): world-model step x 16 no gain; stopped.
- Gravity input, hold-out at 250 / 500: sym+grav 1.39 / 1.53, grav 1.99 / 1.20 (base 1.75 / 1.37, sym 1.30 / 1.01):
  no clear effect yet (single-batch values are noisy).
- New flag `--start_recent K` (default 0: upstream's uniform starts over the buffer): imagined starts from the newest K
  simulator steps only (the world model still samples all of the buffer). The buffer spans ~400 iterations, and
  with a fast-improving actor most uniform starts come from much worse policies. Test:
  tests/test_dex_buffer.py::test_recent_starts_come_from_the_newest_steps_only. Runs: b2k_wmb6_recent250_s0 (newest
  ~100 iterations), b2k_wmb6_recent100_s0 (~40).
- RESULT gravity input at it 1,000: grav 1.382 rad / 0.06 goals, sym+grav 1.282 / 0.28 (base 1.275 / 0.31, sym 1.157 /
  0.50); hold-out no lower (2.13 / 1.80 vs 1.81 / 1.64): the missing tilt is not what limits the world model. Both
  stopped. (Kept as a flag, default off.)
- Phases of a base run: 0-500 the cube is held (eval drops ~0 / min at it 500) but not turned (angle ~2.0); 500-1,000
  turning starts (1.2-1.3 rad); 1,000-1,500 takeoff (1-5 goals); then ~+3.5 goals per 500 iterations, about
  initwm4's slope (+4.75, +3.5): the pretrained world model's lead is mostly an earlier takeoff (~700 iterations).
- Quick-eval noise (+-1-2 goals) now hides the effects under test: reference evals (64 x 2,000, seeds 0 / 1) of the
  it-2,000 checkpoints of the base and symmetry runs running (scratchpad: task b38svhn44); b2k_wmb6_s2 (the base's
  3rd seed, to it 2,000).
- REFERENCE EVALS (64 x 2,000 steps, seeds 0 / 1; goals, drops per world-minute):

  | Checkpoint | Goals | Drops | 30-min fit |
  |---|---|---|---|
  | b2k_wmb6_s0 it 2,000 (base) | 6.59 / 6.80 | 2.16 / 3.16 | 2,131 it |
  | b2k_wmb6_s1 it 2,500 | 7.08 / 7.03 | 1.99 / 2.41 | - |
  | b2k_wmb6_sym_s0 it 2,000 | 6.45 / 7.17 | 2.23 / 2.74 | 2,131 it |
  | b2k_wmb6_sym_s1 it 2,000 | 5.09 / 5.27 | 2.86 / 4.03 | 2,131 it |
  | head_wmb6_s0 it 2,000 (4,096 x 6) | 7.97 / 7.66 | 1.85 / 2.44 | 1,681 it |
  | b2k_wmb9_s0 it 2,000 | 5.16 / 5.13 | 1.59 / 1.97 | 1,722 it |

  The quick evals agree within ~0.5-0.7 goals: the spread is training seed variance, not eval noise. At ~28 min the
  base gives ~6-7 goals (half the release), drops ~2-3 (release 1.66 / 2.46).
- Exploration test: b2k_wmb6_noise03_s0 (`--action_noise 0.3`, default 0.1): in the first ~500 iterations the policy
  only holds the cube, so the world model sees no turning and must extrapolate when the actor starts to turn; more
  collection noise may show it turning dynamics before the policy makes them (the takeoff is what decides 30 min).
- RESULT recent starts HURT: --start_recent 250 at it 1,000 / 1,500: 1.887 rad / 1.211 rad 0.31 goals; --start_recent
  100: 2.018 / 1.657 rad 0.03 goals (base s0: 1.275 / 1.101 rad 3.78 goals). The actor needs the buffer's spread of
  older states (states its current policy no longer visits), not its newest ones. Both stopped; default stays 0.
- b2k_wmb6_s2 (base, seed 2) at it 1,000: 1.530 rad / 0.03 goals (s0 / s1 1.275 / 1.344): a slow seed.
- b2k_wmb6_noise03_s0 at it 500: 1.909 rad (base seeds 2.066-2.157; sym 1.912; initwm4 1.85): the best fresh angle at
  500. Added: b2k_wmb6_noise05_s0 (noise 0.5), b2k_wmb6_noise03_s1 (2nd seed).
- b2k_wmb6_noise03_s0 at it 1,000: 1.300 rad / 0.31 goals / 1.00 drops (base s0 1.275 / 0.31 / 0.44); its hold-out
  is lower (1.20 / 1.65 at 1,000 / 1,250 vs 1.81 / 2.09). b2k_wmb6_s2 at 1,500: 1.299 / 0.66 goals: base goals at
  1,500 span 0.66-3.78 over three seeds.
- Late-phase hypothesis: the 4x actor step gives the fast takeoff but a higher noise floor (its gradient is mostly
  noise), and the fast recipes flatten near 6-8 goals by 3,000-4,000 while the 1x baseline climbs to 16 by 8,000.
  The earlier decay (r30b2k) shrank EVERY step size, the world model's too (the bottleneck). New flags
  `--pi_lr_end_mult / --pi_lr_decay_from / --pi_lr_decay_to`: the actor's step multiplier alone falls linearly
  (`train.pi_lr_scale`, Learner.policy_update(pi_scale=...)); tests: tests/test_dex_pi_lr_schedule.py. Run:
  b2k_wmb6_pidecay_s0 (4x -> 1x over it 1,000-2,100, the 30-minute run's end).
- RESULT exploration noise: 0.3 s0 at 1,500: 1.178 rad / 2.72 goals / 3.47 drops (base s0 1.101 / 3.78 / 2.69); 0.3 s1
  at 1,000: 1.342 / 0.19 (base s1 1.344 / 0.28): no gain, more drops; both stopped. 0.5 s0 at 1,000: 1.201 / 0.22
  (base 1.275 / 0.31), continuing to 1,500. Base s2 at 2,000: 0.985 rad / 4.44 goals / 1.25 drops: base goals at it
  2,000 (quick evals) 7.25 / 4.66 / 4.44 over three seeds, mean 5.45.
- Actor-only decay combined: b2k_wmb6_sym_pidecay_s0 (with the cube symmetry, which took off earlier but gained less
  late), b4k_wmb6_pidecay_s0 (4,096 x 6, the best per iteration: 7.97 / 7.66 at 2,000 in the reference eval, but
  1,681 iterations in 30 min; decays over 1,000-1,680, stops at 1,700).
- RESULT b2k_wmb6_noise05_s0 (`--action_noise 0.5`): 1.119 rad / 4.09 goals / 2.97 drops at 1,500, 1.004 / 8.69 / 2.06
  at 2,000 (base s0 3.78 / 7.25); reference eval at 2,000: 8.23 / 7.27 goals, 1.99 / 2.65 drops (base s0 6.59 /
  6.80, 2.16 / 3.16): ~+1 goal on this seed (noise 0.3 was worse on it). Seeds 1, 2 running (b2k_wmb6_noise05_s1/s2).
- b2k_wmb6_pidecay_s0 at 1,500: 1.095 / 3.62 / 2.78 (identical to the base s0 up to it 1,000, as it must be: same seed,
  the decay starts there; base 3.78 / 2.69): no difference yet.
- RESULT actor-only decay HURTS: b2k_wmb6_pidecay_s0 (identical to the base s0 up to it 1,000) at 2,000: 0.960 rad /
  4.09 goals / 1.94 drops vs the base's 0.988 / 7.25 / 2.31 (live 4.38 vs 5.59). With the all-step-size decay also
  hurting: the actor wants its full 4x step through the 30 minutes. The combined decay runs stopped (still identical
  to their no-decay twins at their last evals). The flags stay (default: no schedule).
- Next: b2k_wmb6_noise05_sym_s0 (noise 0.5 + the cube symmetry: both aim at what the world model sees of turning),
  b2k_wmb6_noise07_s0 (is 0.5 the best noise?), with b2k_wmb6_noise05_s1/s2 (noise 0.5's seeds) running.
- RESULTS at it 1,500, noise 0.5 vs base by seed (angle / goals / drops): s0 1.119 / 4.09 / 2.97 vs 1.101 / 3.78 /
  2.69; s1 1.013 / 3.88 / 3.91 vs 1.226 / 1.28 / 1.22; s2 1.047 / 1.47 / 1.66 vs 1.299 / 0.66 / 1.28. Means: 1.06 vs
  1.21 rad, 3.15 vs 1.9 goals: a consistent gain over three seeds (more drops on s1).
  b2k_wmb6_noise05_sym_s0 at 1,000: 1.028 rad / 0.31 goals: the best fresh angle at 1,000 (sym 1.157, noise 0.5
  1.201, base 1.275; initwm4 1.07). b2k_wmb6_noise07_s0 at 1,000: 1.381 / 0.09: worse, stopped (0.5 ~ the best).
  Added b2k_wmb6_noise05_sym_s1.
- RESULT noise 0.5 at it 2,000 (quick): s0 8.69, s1 8.56, s2 5.25 goals (mean 7.50; base 7.25 / 4.66 / 4.44, mean
  5.45): +38 %. Reference evals at 2,000 (goals / drops, seeds 0 / 1): s0 8.23 / 7.27, 1.99 / 2.65; s1 8.11 / 8.51,
  2.81 / 2.79; s2 6.30 / 5.41, 3.35 / 4.10: mean 7.3 goals, 2.95 drops at ~28 min solo (the release: 13.6 / 14.0 goals,
  1.7 / 2.5 drops). NEW BASE: + `--action_noise 0.5`. b2k_wmb6_noise05_sym_s0 at 1,500: 1.066 / 4.75 / 3.38.
- New flags `--action_noise_end / --action_noise_decay_to` (default: constant noise; `train.action_noise_at`, test in
  tests/test_dex_pi_lr_schedule.py): the collection noise falls linearly. Runs: b2k_wmb6_noise51_s0 (0.5 -> 0.1 by it
  2,100: wide coverage early, on-policy data late against the drops), b4k_wmb6_noise05_s0 (4,096 starts + noise 0.5,
  1,700 iterations = the 30-minute budget).
- RESULT noise 0.5 + cube symmetry (b2k_wmb6_noise05_sym_s0): quick 0.31 / 4.75 / 11.19 / 11.31 goals at it 1,000 /
  1,500 / 2,000 / 2,100 (drops 0.50 / 3.38 / 2.62 / 2.94); REFERENCE EVAL at it 2,100 (~29.6 min solo at 1.184 it/s):
  11.67 / 12.05 goals, 3.02 / 3.09 drops (the release: 13.59 / 13.97, 1.66 / 2.46): 86 % of the release's goals,
  ~1.5x its drops. The two levers compound: noise widens what the world model sees of turning, the symmetry makes
  each window stand for 24. Seed 1 at 1,500: 1.019 rad / 6.00 goals / 3.69 drops (noise 0.5 alone s1 3.88, base s1
  1.28). NEW BASE: `--pi_batch 2048 --wm_batches 6 --action_noise 0.5 --wm_cube_sym` (+ lr4, overlap, critic 8k,
  ema 0.99). (ckpt_002000 was pruned, newest + best kept.)
- Next: b2k_wmb6_noise05_sym_s1 / s2 (seeds), b2k_wmb6_noise51_sym_s0 (noise 0.5 -> 0.1 by 2,100: against the drops).
  Replaced the no-symmetry noise51 and 4,096-start noise runs.
- RESULT b2k_wmb6_noise05_sym_s1: quick 0.47 / 6.00 / 7.47 / 8.00 goals at it 1,000 / 1,500 / 2,000 / 2,100; reference
  eval at 2,100: 7.90 / 7.24 goals, 1.66 / 2.72 drops (the release's drops). Seed 0 11.67 / 12.05: a 2-seed mean of
  ~9.7 goals. Both took off alike by 1,500 (4.75 / 6.00) and then split (11.2 vs 7.5 at 2,000); on seed 1 the
  symmetry adds nothing to noise alone (8.11 / 8.51 at 2,000). Seed variance is now the main obstacle to decisions:
  more seeds (b2k_wmb6_noise05_sym_s2 / s3) and the noise schedule paired on s1 (b2k_wmb6_noise51_sym_s1).
- Next: b2k_wmb6_sym_s1 (the symmetry's 2nd seed), b2k_wmb9_sym_s0 (9 updates with the augmentation: does more
  world-model compute pay more once each window stands for 24?).
- Diagnostic next: initwm3k_s0, the 3,000-iteration world model of lr4_h32_s0 (9k updates, data of a 4x actor) under a
  fresh 4x actor, head off (`--failure_warmup_iters 100000`) as in initwm4 (the 8,000-iteration model: 8.75 goals at
  1,500): how much world-model training the edge needs.
- RESULT seed 2 (b2k_wmb6_noise05_sym_s2), reference eval at 2,100: 6.94 / 6.47 goals, 1.43 / 1.52 drops (quick 7.34 /
  1.44). Three seeds at 2,100 (mean of the two eval seeds): 11.86, 7.57, 6.70 goals: mean 8.7, 64 % of the release;
  drops 3.05, 2.19, 1.48 (the release 2.06). Seed 3 running.
- RESULT seed 3: quick 0.09 / 3.78 / 4.75 / 4.53 goals at 1,000 / 1,500 / 2,000 / 2,100; reference eval at 2,100: 4.57 /
  5.06 goals, 2.16 / 2.34 drops. FOUR seeds at 2,100: 11.86, 7.57, 6.70, 4.82 goals (mean 7.74, 57 % of the release;
  range 2.5x), drops 3.05, 2.19, 1.48, 2.25. Seed 0 was the lucky one. All four take off alike (quick 3.8-6.0 at
  1,500); they part between 1,500 and 2,100 (+6.4, +1.5, +2.4, +0.8). The world model's hold-out does not rank them
  (s0 1.39 at the end, s3 1.33, s2 1.20): its error depends on the data the policy makes.
- `--wm_hand_geom` early: hold-out at 400 / 500 (one batch each) 1.04 / 0.93, 1.04 / 0.94, 0.80 / 0.70 (seeds 0-2) vs
  the baseline's 1.09 / 1.01, 0.94 / 1.00, 1.09 / 0.76: ~6 % lower, within the noise; its training loss is a little
  higher (0.064 vs 0.056 at 500): it memorizes a little less. Not the large gain a much better inductive bias would
  show; the goals at 1,900 / 2,100 decide.
- Added `--wm_geom_reuse_fk` (the window's later steps reuse the head's stop-gradient kinematics; loss value
  identical, tested) to remove most of the +92 ms if the inputs pay.
- Run b4k_wmb3_noise05_sym_s0: 4,096 starts x 3 world-model updates (1.153 it/s solo, the same iterations as b2k x
  6): now that noise + symmetry feed the world model better, does a less noisy actor batch (and maybe a smaller seed
  spread) pay more than the extra 3 updates?
- `--wm_hand_geom` at 1,425 (quick): 5.34 / 4.12 / 4.75 goals (mean 4.74) vs the baseline at 1,500: 4.75 / 6.00 / 4.97 /
  3.78 (mean 4.88): level per iteration so far, i.e. behind per wall-clock (+10 % time). 1,900 / 2,100 to come.
- New flags `--late_from / --late_pi_batch / --late_wm_batches` (train.pi_batch_at / wm_batches_at; tests:
  tests/test_dex_late_phase.py; the switch iteration retraces, so it runs serially under --overlap). Hypothesis: the
  seeds part between 1,500 and 2,100 because the 2,048-start actor gradient is too noisy for the fine late phase
  (2,048 plateaus ~6 goals, 4,096 keeps climbing); 2,048 x 6 and 4,096 x 3 cost the same per iteration (1.167 vs 1.153
  it/s solo), so switching at 1,200 is free. Paired design: the same seed is bit-identical to its baseline up to the
  switch, so each pair differs only by the late phase. Runs: b2k_wmb6_noise05_sym_late4k3_s3 / s1 (the weak seeds,
  4.82 / 7.57), s0 / s2 next. At it 100 both are bit-identical to their baselines (as designed). Paused ~35 min
  (SIGSTOP) while six runs had the Mac at 14 % free memory, 5.2 GB swap.
- RESULT `--wm_hand_geom` (quick evals, goals / drops): seed 0 9.53 / 1.78 at 1,900, 10.00 / 2.09 at 2,100; seed 1
  10.28 / 1.66, 13.13 / 1.66; seed 2 8.63 / 2.28, 11.09 / 1.84. Means 9.48 at 1,900 (the 30-minute point at its
  speed), 11.41 at 2,100, vs the baseline at 2,100: 11.31 / 8.00 / 7.34 (same seeds, mean 8.88; drops 2.94 / ? / 1.44):
  +28 % per iteration, +7 % at equal time, fewer drops. Seeds 1 and 2 (the baseline's weak ones) gain most: the seed
  spread shrinks (10.0-13.1 vs 7.3-11.3). Reference evals running. NEW BASE candidate.
- b4k_wmb3_noise05_sym_s0 at 1,500: 3.53 goals / 7.00 drops / 1.33 rad vs b2k x 6 s0 4.75 / 3.38 / 1.07: worse; the
  3 world-model updates cost more than the 4,096 starts give (as before the augmentation).
- Runs b2k_wmb6_noise05_sym_geomr_s0/s1: `--wm_geom_reuse_fk`, i.e. the inputs at ~no cost if they learn the same.
- RESULT `--wm_hand_geom` REFERENCE evals (goals, mean of eval seeds 0 / 1; drops): at 1,900: s0 9.60, s1 10.22, s2
  8.71 (mean 9.51; drops 1.88 / 2.13 / 1.96); at 2,100: s0 10.29, s1 12.90, s2 11.45 (mean 11.55 = 84 % of the
  release's 13.78; drops 2.55 / 2.36 / 1.63, mean 2.18 vs the release's 2.06). Baseline at 2,100, same seeds: 11.86 /
  7.57 / 6.70 (mean 8.71): +33 % per iteration. NEW BASE (with the kinematics reuse if it holds). Goals still climb
  ~1 per 100 iterations at the end: every 10 % of speed is worth ~2 goals now.
- RESULT b4k_wmb3_noise05_sym_s0 at 2,100 (quick): 5.56 goals / 5.06 drops vs 2,048 x 6 s0 11.31 / 2.94: 4,096 x 3 is
  much worse.
- New `--wm_hand_sdf` (each hand point's signed distance to the cube's box, learner.box_sdf; the box is read from the
  model, task.cube_half; tests/test_dex_wm_hand_sdf.py): contact is a non-smooth function of the cube-frame points.
  Run b2k_wmb6_noise05_sym_geom_sdf_s1 (pairs with geom s1).
- Speed: a world-model update runs at ~4.2 TFLOPS (69 ms for ~240 GFLOP), about half the GPU's bf16 peak, so the
  remaining speed is in FLOPs. The world model memorizes (it is not capacity-bound) and the hand points make its job
  easier: a narrower one (768: ~0.6x the FLOPs) may now learn as well per iteration. Solo timing of 1024 / 768 / 512
  (+ 768 x 8 updates) with the inputs + reuse: scratchpad timing4.sh.
- RESULT solo timing with `--wm_hand_geom --wm_geom_reuse_fk` (it/s; iterations in 30 min): 1024 1.123 (2,020; the
  reuse removes ~2/3 of the inputs' cost: 1.167 without them, 1.048 without the reuse); 768 1.379 (2,480); 512 1.663
  (2,990); 768 x 8 updates 1.206 (2,170). Runs to the time-matched stop: b2k_wmb6_noise05_sym_geomr_w768_s0 (2,480),
  b2k_wmb6_noise05_sym_geomr_w512_s0 / s1 (2,990). Their 1024 twins: b2k_wmb6_noise05_sym_geomr_s0 / s1.
- Stopped the late-switch runs at it 250 (before their switch): 4,096 x 3 lost badly from the start, and after the
  switch a paired run diverges like another seed anyway, so the pairing buys less than planned.
- RESULT the noise schedule HURTS: b2k_wmb6_noise51_sym_s0 (0.5 -> 0.1 by 2,100) reference eval at 2,100: 5.77 / 5.84
  goals, 2.30 / 2.95 drops vs constant 0.5 on the same seed 11.67 / 12.05, 3.02 / 3.09: half the goals for ~20 % fewer
  drops. The world model needs the wide data to the end. Seed-1 twin stopped at ~it 1,200.
- Next: `--wm_hand_geom` (new): the world model also gets the hand's points (the 21 cage bodies' origins + the 5
  fingertip sites) relative to the cube's center in the cube's body frame (learner.hand_in_cube, 78 inputs). The
  error is mostly the cube's rotation, which contacts drive, and contacts depend on where the fingers are against
  the cube's faces; from joint angles + cube pose the network has to learn the hand's kinematics and this transform
  itself, from ~1,000 worlds' data. The points rotate with the cube symmetry (S^T per point), so the augmentation
  stays consistent; the rollout reuses the state's kinematics it already computes. Tests:
  tests/test_dex_wm_hand_geom.py. Solo timing (150 iterations, own runs paused): 1.048 it/s vs 1.167 without (+92 ms
  per iteration: the world-model loss's 6 x 8 kinematics passes with their backward), so 30 minutes = ~1,890
  iterations. Runs b2k_wmb6_noise05_sym_geom_s0/s1/s2 (checkpoints every 475: 1,900 = the time-matched point, 2,100 =
  the iteration-matched one) vs the three baseline seeds. If it pays, the cost can mostly go: the head already
  computes the next state's kinematics (stop-gradient) in the same loop, and the hand's points depend only on q.

- INTERIM at it 1,000 (quick evals, goals / angle rad; before the takeoff, so weak evidence): 1024 + reuse s0 0.09 /
  1.35, s1 0.22 / 1.21 (no-reuse twins at 950: 0.19 / 1.17, 0.19 / 1.21); 768 s0 1.16 / 0.83 (best so far); 512 s0
  0.53 / 0.93, s1 0.25 / 1.19. `--wm_hand_sdf` s1: world-model hold-out error 0.65-0.70 from it 400 on vs 1.0-1.3
  for the same seed without it (-40 %; train 0.05 vs 0.07), but the quick eval at 950 is 0.03 goals / 1.31 rad vs
  0.19 / 1.21. Next readings at 1,500 (1,425 for the SDF run).

- At it 1,500 (quick evals, goals / drops / angle rad; the no-reuse geom twins at 1,425): 1024 + reuse s0 2.41 / 3.00 /
  1.14 (geom s0 5.34 / 3.03 / 1.12), s1 4.72 / 4.84 / 1.05 (geom s1 4.12 / 4.59 / 1.12); 768 s0 5.97 / 2.84 / 0.94;
  512 s0 5.06 / 4.41 / 1.15, s1 3.81 / 4.44 / 1.13. The reuse is mixed (s0 behind, s1 level); it cuts the gradient
  from the hand's points of a predicted state back into the earlier steps of the 8-step window (the loss value is
  the same), so it is not a free identity. The narrower world models keep pace per iteration so far. `--wm_hand_sdf`
  s1 at 1,425: 1.00 / 0.16 / 0.86 (live 2.22 / 1.12): the lowest angle and ~1/30 the drops of any run at this point,
  but few goals yet: a cautious policy (it keeps the cube and turns it, but slowly).

- RESULT `--wm_geom_reuse_fk` LOSES. Reference evals (goals, eval seeds 0 / 1; drops): s0 at 2,000 8.02 / 7.22 (2.04 /
  3.14), at 2,100 9.52 / 9.40 (2.44 / 3.16); s1 at 2,000 9.05 / 9.14 (2.11 / 2.48). The no-reuse twins at 2,100: s0
  10.29, s1 12.90 (quick at 2,100: reuse 9.59 / 9.41 vs 10.00 / 13.12). ~-18 % per iteration for +7 % speed: the
  gradient through the predicted states' hand points matters. Dropped; the narrower world models below were run
  with it, so they are confounded.
- Narrower world models (with the reuse), quick evals at 2,000: 768 s0 8.75 / 3.47 (1024 reuse s0 7.16 / 2.00); 512
  s0 6.97 / 3.06, s1 5.31 / 2.59 (1024 reuse s1 9.84 / 1.91). 512 is behind per iteration; w512_s1 stopped at ~2,200
  to free the GPU (six trainers + evals had each at 0.18 it/s). w768_s0 continues to 2,480, w512_s0 to 2,990.
- `--wm_hand_sdf` s1 at 1,900 (quick): 11.06 goals / 1.25 drops vs geom s1 10.28 / 1.66; live 8.94 / 0.84 vs 8.91 /
  2.00. Seeds 0 and 2 launched (b2k_wmb6_noise05_sym_geom_sdf_s0 / s2) for 3 seeds.
- New `--wm_hand_vel` (learner.hand_vel_in_cube; tests: tests/test_dex_wm_hand_vel.py, incl. a finite-difference check
  that it is the time derivative of the cube-frame points): each hand point's velocity relative to the cube's material
  point under it, in the cube's frame, R^T (V_i - v - w x (P_i - p)). Friction depends on how a finger slides on a
  face; from qd the network would have to learn J(q) qd in a rotating frame. One kinematics pass with velocities
  serves the points too. Run b2k_wmb6_noise05_sym_geom_sdf_vel_s1 (pairs with geom_sdf_s1).

- RESULT `--wm_hand_sdf` s1 REFERENCE evals (goals, eval seeds 0 / 1; drops): at 1,900 10.83 / 11.51 (0.94 / 1.27), at
  2,100 12.52 / 12.52 (1.31 / 1.97) vs geom s1 at 1,900 10.22 / 10.22 (1.66 / 2.60), at 2,100 12.90 (drops 2.36): +9 %
  goals at the 30-minute point, level at 2,100, and 30-50 % fewer drops throughout (the world model's hold-out
  error is ~40 % lower). geomr s1 at 2,100: 10.03 / 9.68 (2.46 / 3.00) confirms the reuse's loss. Seeds 0 / 2
  running. Solo timing of the inputs without reuse, +/- `--wm_hand_vel`, at 1024 / 768: scratchpad timing5.sh.

- RESULT solo timing (scratchpad timing5.sh; it/s, iterations in 30 min), all `--wm_hand_geom --wm_hand_sdf` without
  the reuse: 1024 1.018 (1,832); + `--wm_hand_vel` 0.886 (1,594: the kinematics with velocities and their backward
  cost +13 %); 768 1.237 (2,227); 768 + vel 1.059 (1,906). At 1024 the 30-minute point (~1,830) is ~11 goals on seed
  1: short. Candidate: SDF at 768 (2,227 iterations, if it learns per iteration like 1024; the reuse runs suggest
  768 does). Runs b2k_wmb6_noise05_sym_sdf_w768_s0/s1/s2, --stop_after 2228 --ckpt_every 557 (the last checkpoint is
  the time-matched one). Stopped (to free the GPU) the 1024 SDF seeds 0 / 2 at it 150 (moved to scratchpad/aborted)
  and w512_s0 (with the reuse) at 2,300.

- RESULT w768_s0 (with the reuse) at its time-matched stop 2,480 (quick): 12.56 goals / 2.75 drops (live 11.81 /
  3.47) vs the 1024 reuse twin at 2,100 9.59 / 2.69: the narrower world model wins at equal time on seed 0.
- w768_s0 (reuse) REFERENCE evals: at 2,000 8.93 / 9.16 goals (2.88 / 3.56 drops; the 1024 reuse twin 8.02 / 7.22), at
  2,480 13.24 / 11.74 (mean 12.49; drops 2.86 / 3.28): 91 % of the release's goals at its 30-minute point on one
  seed, but 1.5x its drops.
- RESULT `--wm_hand_vel` LOSES early: hold-out error 0.91 / 0.92 / 0.94 at 250 / 500 / 750 vs 0.91 / 0.68 / 0.68 for
  the SDF run without it (same seed), quick eval at 950 0.19 goals / 1.50 rad vs 0.03 / 1.31; with its +13 % cost it
  cannot pay. Stopped at ~1,000. (Velocities add 78 inputs the world model overfits rather than generalizes from.)
- Launched b2k_wmb6_noise05_sym_sdf_w768_s3 (the baseline's weakest seed) for a 4-seed estimate of the candidate.

- RESULT the candidate (SDF, 768-wide world model, no reuse) at its 30-minute point, it 2,228. REFERENCE evals (goals,
  eval seeds 0 / 1; drops): s0 15.19 / 15.73 (1.38 / 1.48), s1 14.48 / 13.92 (1.50 / 1.57), s2 10.69 / 11.67 (0.94 /
  1.52). Means 13.45 / 13.77 goals, 1.27 / 1.52 drops vs the release's 13.59 / 13.97, 1.66 / 2.46: 99 % of its goals
  with ~30 % fewer drops; seeds 0 and 1 beat it, seed 2 is at 81 %. (Quick evals: 15.88 / 14.47 / 11.31 goals.) The
  climb from 1,671 (7.5 / 6.8 / 3.5) to 2,228 is ~1.3 goals per 100 iterations, so the extra iterations of the
  768-wide model are what carry it. Now `--preset macmimic30` (tests/test_dex_presets.py: it is exactly these runs'
  arguments). Seed 3 (the baseline's weakest) running; then the solo `--max_hours 0.5` verification
  (scratchpad solo30.sh, logs/dex/macmimic30_solo_s0 / s1).

- RESULT seed 3 (the baseline's weakest) at 2,228, REFERENCE: 13.83 / 14.41 goals, 0.98 / 1.08 drops: above the
  release. 4-seed means at 2,228: 13.55 / 13.93 goals (99.7 % of the release), 1.20 / 1.42 drops.
- RESULT SOLO 30-MINUTE VERIFICATION (`--preset macmimic30 --max_hours 0.5`, nothing else on the GPU), REFERENCE evals:
  seed 0 stopped at it 2,258 after 30.01 min of training: 15.45 / 15.75 goals, 1.34 / 1.52 drops; seed 1 at 2,260
  after 30.01 min: 15.23 / 14.86 goals, 1.29 / 1.57 drops. Both beat the release on goals and drops. The solo runs are
  bit-identical to the shared runs at equal iterations (same log line at 2,200, same quick eval at 2,228), so the
  shared runs' 2,228 checkpoints are what a solo run saves at ~29.6 minutes. Solo runs ~1.25 it/s (29.2 min at 2,200).
- RESULT seeds 2 and 3 SOLO: seed 2 stopped at 2,256 (30.00 min): 10.73 / 11.65 goals, 1.17 / 1.48 drops; seed 3 at
  2,257 (30.00 min): 14.30 / 13.83 goals, 1.41 / 1.48 drops (again bit-identical to the shared runs at 2,200). 4-SEED
  SOLO MEANS: 13.93 / 14.02 goals, 1.30 / 1.51 drops vs the release's 13.59 / 13.97, 1.66 / 2.46. The goal is met.
  Seed 2 (80 %) is the remaining weakness: its goals climb late (quick eval at 1,671: 3.5 vs 7.5 / 6.8 for seeds
  0 / 1).

## 20-minute push (goal 2026-11-25: the release's numbers within 20 minutes of solo training)

`macmimic30` at 1.25 it/s gives ~1,500 iterations in 20 minutes, where its quick evals are still taking off (mean 0.27
goals at it 1,114, 6.66 at 1,671 over seeds 0-3): 20 minutes needs ~1.5x, from speed and from an earlier takeoff.

- Solo timing of `macmimic30` variants (scratchpad timing7.sh / timing8.sh; 150 iterations, quiet GPU; it/s, change):

  | Variant | it/s | | 20 min = iterations |
  |---|---|---|---|
  | `macmimic30` | 1.254 | | 1,505 |
  | `--horizon 24` | 1.383 | +10 % | 1,660 |
  | `--pi_batch 1536` | 1.335 | +6 % | 1,600 |
  | `--critic_epochs 3` | 1.327 | +6 % | 1,590 |
  | `--wm_batches 5` | 1.362 | +9 % | 1,630 |
  | `--wm_window 6` | 1.410 | +12 % | 1,690 |
  | horizon 24 + window 6 + critic epochs 3 ("fast") | 1.694 | +35 % | 2,033 |
  | `--wm_kin_prior` | 1.238 | -1 % | 1,486 |

  Serial profile (`--no-overlap --profile`, 1.130 it/s): 6 world-model updates 401 ms (67 ms each at 768 wide, as much
  as the plain 1024 model: the hand kinematics of the 8-step window with their backward and the termination head's
  features are ~half of it), policy + critic 450 ms, collection 33 ms; the overlap hides only ~90 ms.
- New `--wm_kin_prior` (networks.kinematic_delta; tests/test_dex_wm_kin_prior.py): the world model predicted every
  delta channel independently, the joint angles, cube position and rotation apart from the velocities, though cube
  rotation + position are 70 % of its error and the error grows 10x over the window (open-loop drift). The palm is
  fixed within an episode (mocap set at reset), so in the palm frame dq/dt = qd, dp/dt = v, dR/dt = [w]x R; with
  the simulator's 2 semi-implicit substeps a step moves by dt (v0 / 4 + 3 v1 / 4). With the flag those channels are
  that integral of the predicted velocities plus a learned residual (the network's output times the delta's std).
  On random-action simulator steps the prior leaves 13 % (joint angles), 13 % (cube position), 20 % (rotation) of each
  channel's RMS (substeps 1 / 4 in the formula: 20-25 %): the network has ~96-98 % less to learn there.
- Runs (paired with the bit-identical baseline logs macmimic30_solo_s0 / s1 at it 557 / 1,114 / 1,671 and the
  hold-out every 250): m20_kin_s0 / s1 (prior), m20_fast_s0 / s1 (the "fast" variant to its 20-minute point 2,033),
  m20_fastkin_s0 (both).
- At it 557 (quick evals: angle rad; baseline solo s0 / s1 1.945 / 1.971, s2 / s3 1.967 / 1.627): `--wm_kin_prior` s0
  1.622, s1 1.683 (both ~0.3 rad ahead; weak evidence this early); fast s0 2.061, s1 1.985, fast + prior s0 2.169. No
  goals yet anywhere. The fast runs' hold-out (0.49-0.66 at 500) is over 6-step windows: not comparable.
- At it 1,114 (angle / goals / drops; baseline s0 0.989 / 0.31 / 0.38, s1 1.310 / 0.44 / 0.25): prior s0 0.904 / 0.53 /
  0.28, s1 1.118 / 0.06 / 0.22 (hold-out at 1,000 0.826 / 0.743 vs 0.871 / 0.821); fast s0 1.651 / 0.09, s1 1.369 /
  0.06; fast + prior s0 1.448 / 0.03.
- RESULT at it 1,671 (baseline s0 0.922 / 7.50 / 0.81, s1 0.929 / 6.75 / 1.56): prior s0 0.969 / 7.66 / 1.50, s1
  0.972 / 7.84 / 2.00 (live actor 7.44 / 1.66 and 8.41 / 2.47). Neutral: +0.6 goals and +0.6 drops on average, the
  angle 0.04-0.05 rad behind, all within seed noise; its early angle lead (0.3 rad at 557) did not move the takeoff.
  Hold-out at 1,650 0.956 / 1.045 (baseline ~0.99 / 0.96 at 1,500): the prior does not keep the model more accurate
  once the policy turns the cube. Not adopted (it costs 1 %).
- RESULT fast at its 20-minute point, it 2,033: s0 0.06 goals (1.531 rad: no takeoff), s1 5.88 / 1.19, fast + prior
  s0 4.09 / 1.00. The baseline at 20 minutes (it ~1,505) is between its 1,114 and 1,671 evals; its training-episode
  goals at 1,500 (0.15-0.48 over 4 seeds) match or beat fast's at 2,000 (0.04 / 0.46 / 0.24). The 35 % more
  iterations do not pay for what horizon 24 + window 6 + critic epochs 3 lose per iteration: lost. Seed 0 never
  takes off by 2,033, as with horizon 16 earlier: horizon (or window) is the likely culprit, not the critic cut.
- Where this leaves 20 minutes: the baseline's takeoff (ep goals ~0.3 at 1,500, ~2.2 at 2,000) has to come ~600
  iterations earlier, or each iteration has to get ~1.5x cheaper without learning less. Neither the prior nor the
  "fast" cut does either.
- World-model update of `macmimic30` (scratchpad prof_wm30.py; 768^3, 2,048 x 8, hand geometry + SDF, quiet GPU):
  63.1 ms in full; without the gradient through the hand kinematics of the predicted states 53.6 ms (-15 %); without
  the termination head's features + update 51.9 ms (the head: 11 ms, 18 %); both 42.4 ms. Per iteration (6 batches)
  that is up to -57 ms and -67 ms of ~800.
- New flags (default off; tests/test_dex_wm_geom_sg.py, tests/test_dex_stagger.py):
  - `--wm_geom_sg`: world-model training sees the hand geometry of its predicted states without a gradient through
    the kinematics (the loss is unchanged; the state keeps its own gradient through the window; imagination unchanged).
  - `--head_every k`: the termination head trains on every k-th world-model batch only (always the iteration's last).
  - `--stagger_starts`: the training worlds' first episodes end at a uniform 1..2,500 steps. Upstream starts all
    worlds together: until it ~1,000 every world has the same age, the 400-iteration replay holds no fresh-episode
    states after it ~160 (the evaluation starts fresh episodes), and all worlds time out in one wave at it ~1,000,
    after which drops dominate for ~300 iterations (b2k_wmb6_sym_s0's timeline) - right where the takeoff is. Costs
    nothing per iteration.
- Solo timing (scratchpad timing9.sh, 150 iterations, it/s): base 1.254; `--wm_geom_sg` 1.350 (+7.7 %); `--head_every 2`
  1.307 (+4.2 %); both 1.411 (+12.5 %); with `--head_every 3` 1.433 (+14.3 %); both + `--critic_epochs 3 --pi_batch
  1536` 1.623 (+29.5 %: 1,948 iterations in 20 minutes).
- Runs (to it 1,671, paired with macmimic30_solo_s0 / s1): m20_stag_s0 / s1 (`--stagger_starts`), m20_sgh2_s0 / s1
  (`--wm_geom_sg --head_every 2`), m20_sgh2cb_s0 (+ `--critic_epochs 3 --pi_batch 1536`), m20_win6_s0 (`--wm_window 6`
  alone: which half of "fast" stopped seed 0's takeoff; horizon 24 left out, as horizon 16 delayed it before).
- At it 557 (angle rad; baseline s0 / s1 1.945 / 1.971, hold-out at 500 0.898 / 0.657): stagger s0 2.026, s1 1.719
  (hold-out 0.690 / 0.753); sg + head/2 s0 1.981, s1 1.806 (0.684 / 0.667); + critic epochs 3 + batch 1,536 s0 1.983;
  window 6 s0 2.030. All within the early noise (~0.3 rad between seeds); no goals yet.
- At it 1,114 (angle / goals / drops; baseline s0 0.989 / 0.31 / 0.38, s1 1.310 / 0.44 / 0.25): stagger s0 0.997 / 0.38
  / 0.28 (live 0.62 goals), s1 0.909 / 1.72 / 0.41 (live 1.34; baseline live 0.34 / 0.69); sg + head/2 s0 1.196 / 0.19,
  s1 1.292 / 0.03; + critic 3 + batch 1,536 s0 1.407 / 0.03; window 6 s0 1.295 / 0.09. The training logs show the
  mechanism: at it 1,100 the baseline's drop fraction of ending episodes is 0.38 / 0.57 with episodes shrinking to
  1,700 / 1,200 steps (the post-timeout wave), the staggered runs' 0.14 / 0.18 at 2,200 steps. Stagger ahead on s1,
  level on s0; the speed variants and window 6 behind per iteration on s0 (sg + head/2 by ~12 % of iterations is what
  it buys back in time).
- RESULT at it 1,671 (angle / goals / drops; baseline s0 0.922 / 7.50 / 0.81, s1 0.929 / 6.75 / 1.56, s2 0.853 / 3.47 /
  1.47, s3 1.047 / 8.91 / 1.94):

  | Run | s0 | s1 | goals, mean of s0 / s1 |
  |---|---|---|---|
  | baseline | 0.922 / 7.50 / 0.81 | 0.929 / 6.75 / 1.56 | 7.13 |
  | `--stagger_starts` | 0.926 / **8.75** / 1.34 | 0.952 / **10.38** / 1.38 | **9.57** (+34 %) |
  | `--wm_geom_sg --head_every 2` | 1.018 / 7.69 / 2.69 | 0.918 / 4.91 / 1.44 | 6.30 |
  | + `--critic_epochs 3 --pi_batch 1536` | 0.991 / 5.12 / 1.91 | | |
  | `--wm_window 6` | 0.970 / 4.06 / 0.88 | | |

  Staggered starts: ahead on both seeds (live actor 7.97 / 9.72 vs 7.62 / 6.41); training-episode goals at 1,500
  0.31 / 0.93 vs 0.34 / 0.15. It costs nothing: ADOPT (pending seeds 2 / 3). The cheaper update loses ~12 % of goals
  per iteration for 12.5 % more iterations (about even per minute at 1,671, where goals still grow faster than
  linearly, so ahead in time), but s0's drops tripled (2.69; the head trained half as often?). Window 6 alone
  loses half the goals at 1,671: the world model's 8-step window matters (and with horizon 24 it stopped seed 0).
- Estimated goals at 20 minutes of solo training, per it/s: base ~1,505 iterations (~4), stagger ~1,505 (~6),
  stagger + sg + head/2 1,693, + critic 3 + batch 1,536 1,948. Next: those two at their 20-minute iteration on
  seeds 0 / 1 with stagger (m20_ssh_s0 / s1 to 1,693; m20_sshcb_s0 / s1 to 1,948), and stagger on seeds 2 / 3 to
  1,671 (m20_stag_s2 / s3).
- At it 1,114 (angle / goals): stagger s2 1.067 / 0.59 (baseline s2 1.115 / 0.12), s3 1.322 / 0.25 (baseline 1.061 /
  0.22); stagger + sg + head/2 s0 1.001 / 0.25, s1 1.169 / 0.00 (stagger alone 0.997 / 0.38, 0.909 / 1.72); + critic 3
  + batch 1,536 s0 1.301 / 0.09, s1 1.356 / 0.09.
- RESULT stagger on 4 seeds at it 1,671 (goals / drops): s0 8.75 / 1.34, s1 10.38 / 1.38, s2 8.81 / 1.25, s3 7.75 /
  1.25: mean 8.92 / 1.31 vs the baseline's 6.66 / 1.45 (7.50 / 0.81, 6.75 / 1.56, 3.47 / 1.47, 8.91 / 1.94): +34 %
  goals, fewer drops, and the seed spread shrinks (7.8-10.4 vs 3.5-8.9; the weak seed 2 gains most). ADOPTED for
  the 20-minute recipe.
- RESULT stagger + sg + head/2 at its 20-minute point, it 1,693: s0 7.75 / 2.00, s1 6.09 / 1.97 (at 1,671: 7.69 /
  1.81, 4.88 / 2.16, vs stagger alone 8.75 / 1.34, 10.38 / 1.38): -2.6 goals and +0.6 drops at equal iterations, more
  than the 12.5 % more iterations buy back over this stretch (stagger alone at 1,505, its 20 minutes, is between
  its 1,114 and 1,671 evals: unmeasured). The drops rise in all 4 head/2 runs (1.8-2.7 vs 1.3-1.4): halving the head's
  updates is likely what costs; sg alone untested on stagger.
- RESULT stagger + sg + head/2 + critic epochs 3 + batch 1,536 ("sshcb", 1.623 it/s) at its 20-minute point, it
  1,948: s0 9.16 / 2.34, s1 8.75 / 1.84 (live 7.22 / 3.94, 7.09 / 1.44): mean 8.96 goals / 2.09 drops, the best
  20-minute estimate so far (stagger + sg + head/2 at its 1,693: 6.92). By iteration it trails (1,671: 3.94 / 2.91 vs
  stagger alone 8.75 / 10.38) but gets 30 % more of them. Still ~1.5x short of 13.6.
- Solo timing (scratchpad timing10.sh): sshcb with `--pi_batch 1024` 1.750 it/s (2,100 / 20 min); with `--critic_epochs
  2` 1.673 (2,008); without head/2 1.540 (1,848).
- New flag `--action_noise_spread s` (train.noise_factors; tests/test_dex_noise_spread.py): per-world noise factors
  evenly over [1 - s, 1 + s], shuffled (Ape-X-style exploration levels, mean unchanged). Noise 0.1 -> 0.3 -> 0.5 was
  a large gain and 0.7 worse; a spread may keep 0.5's on-policy data and add the high-noise worlds' coverage.
- Runs on sshcb at their 20-minute points (vs sshcb s0 / s1 9.16 / 8.75): m20_cbnz_s0 / s1 (+ spread 0.8: noise
  0.1-0.9, to 1,948), m20_cbbuf5_s0 / s1 (+ `--buffer_steps 500`: the world model's data from the newest ~200
  iterations instead of ~400; 2,000 lost before; to 1,948), m20_b1k_s0 / s1 (`--pi_batch 1024`, to 2,100).
- At it 1,114 (angle / goals / drops; sshcb s0 1.301 / 0.09 / 0.22, s1 1.356 / 0.09 / 0.16): spread 0.8 s0 1.464 / 0.06 /
  0.06, s1 1.353 / 0.00 / 0.16 (level to slightly behind); buffer 500 s0 1.802 / 0.00 / 0.06, s1 1.561 / 0.03 / 0.16
  (0.2-0.5 rad behind on both seeds, as 2,000 lost before: the 1,000-step buffer stays; stopped); batch 1,024 s0
  1.378 / 0.09 / 0.22, s1 1.334 / 0.09 / 0.25 (level per iteration, with 8 % more iterations).
- New flag `--action_noise_rho r` (train.ar1_noise; tests/test_dex_noise_rho.py): the collection noise as an AR(1)
  process per world and joint, e_t = r e_(t-1) + sqrt(1 - r^2) n_t (stationary std 1, lag-k correlation r^k). The
  action is an offset target through an EMA filter at 50 Hz, which averages white noise away: at noise 0.5 the
  fingers barely move off the policy's targets, and the world model sees few cube rotations it did not cause.
  Correlated noise (r 0.8: ~5 steps, 0.1 s) moves the fingers. Runs m20_cbou_s0 / s1 (sshcb + r 0.8, to 1,948) in
  the buffer runs' place.
- RESULT at the 20-minute points (goals / drops; sshcb at 1,948: s0 9.16 / 2.34, s1 8.75 / 1.84): spread 0.8 at 1,948
  s0 0.16 / 0.19 (no takeoff; 0.06 at 1,671), s1 9.31 / 1.75; batch 1,024 at 2,100 s0 2.59 / 0.75, s1 8.53 / 1.66
  (0.25 / 0.88 at 1,671). Both lost on seed 0's takeoff. Goals near the takeoff swing by +-5 on a ~150-iteration
  shift, so these are 2-seed reads of the takeoff's timing, not of the slope.
- RESULT `--action_noise_rho 0.8` at it 1,114: s0 1.650 / 0.03 / 0.22, s1 1.433 / 0.06 / 0.09 (sshcb 1.301 / 1.356 rad);
  training-episode drop fractions 0.6-0.75 (sshcb 0.3-0.4), shorter episodes, higher world-model loss. At noise 0.5
  the correlated process moves the EMA-filtered targets ~1.9x as far as white noise (std 0.20 vs 0.105 rad): that is
  noise 0.7's regime, which lost before. Stopped. (An amplitude-matched test would be noise ~0.27 at r 0.8.)
- Policy-update profile (scratchpad prof_pi30.py / prof_step30.py, sshcb shapes, GPU shared with 2 runs, so ratios
  only): actor update 705 ms (its forward 197: the backward is 2.6x), critic fit 127, a world-model update 116 (89
  without the head). Per iteration solo that is ~43 % world model, ~49 % actor, ~9 % critic. In the imagined step
  no piece dominates: kinematics with velocities ~30 %, the world model's own layers ~25 %, then reward, geometry
  inputs, context, head, actor, observation noise (3-15 % each); the termination head 4 %, observation noise 2 %,
  pushes 3 %. A 2,048 -> 1,024 batch saves only ~15 % of the iteration: the actor update is mostly latency (many
  small ops over 32 sequential steps), not FLOPs. No single cheap win; two GPU streams do not overlap (macmimic).
- Reading of the gap: after the takeoff goals rise ~2 per 100 iterations, so sshcb's 8.96 at 1,948 puts 13.6 near
  ~2,200 iterations, ~22-23 minutes: 10-15 % short in time, not 1.5x.
- New flags `--late_critic_epochs`, `--late_head_every` (with `--late_from`; tests/test_dex_late_phase.py): a cheaper
  early phase. Batch 1,024 was level with 1,536 at it 1,114, so the plateau before the takeoff may not need the
  full update. Runs: m20_early_s0 / s1 (to it 1,000: batch 1,024, critic epochs 2, head every 3, ~1.83 it/s
  estimated; then sshcb; to 2,061 = 20 min estimated), m20_cb2_s0 / s1 (sshcb with critic epochs 2, 1.673 it/s, to
  2,008), m20_sshcb_s2 / s3 (sshcb's seeds 2 / 3 at 1,948: a 4-seed estimate).
- At it 1,114 (angle / goals / drops; sshcb s0 1.301 / 0.09 / 0.22, s1 1.356 / 0.09 / 0.16): sshcb s2 1.241 / 0.06 /
  0.28, s3 1.196 / 0.09 / 0.19 (seeds 2 / 3 at least as far along as 0 / 1); early s0 1.805 / 0.00 / 0.06 (0.5 rad
  behind, pi loss still -12 at 1,150: no takeoff yet), s1 1.146 / 0.06 / 0.28 (ahead); critic epochs 2 s0 1.247 /
  0.19 / 0.19, s1 1.334 / 0.03 / 0.28 (level). Running on to the 20-minute points.
- RESULT at the 20-minute points (quick goals / drops): sshcb s2 6.47 / 2.28, s3 8.91 / 2.41 at 1,948: sshcb's 4-SEED
  MEAN 8.32 goals / 2.22 drops (9.16, 8.75, 6.47, 8.91), 61 % of the release's 13.6. Early phase at 2,061 s0 1.59 /
  0.66, s1 3.62 / 0.62: LOST badly (s1 was ahead at 1,114 and stalled; the cheap early updates cost the takeoff, so
  the plateau is not idle time). Critic epochs 2 at 2,008 s0 10.62 / 2.12, s1 5.94 / 2.22 (mean 8.28 vs sshcb's 8.96
  on s0 / s1): neutral within the takeoff noise; not adopted (3 % faster, no measured gain).
- Why the takeoff is late (mdp.ReorientTask): a goal counts after 13 steps within 0.2 rad, and the hold bonus inside
  the 50-step success window (4.7 x the window's count per second) dwarfs the orientation term (15 x a linear
  ramp, flat inside 0.2 rad); imagination's soft success logic passes gradients only near the goal. Before the
  takeoff the replay holds almost no starts within reach of 0.2 rad (quick-eval angles ~1.2-1.3 rad at 1,114), so
  the success window and its bonus are almost never imagined until the policy already gets close.
- New flags `--imag_goal_frac f --imag_goal_max a` (learner.relabel_goals; tests/test_dex_imag_goal.py): a fraction f
  of the imagined starts get a goal at a uniform angle in [0, a] about a random axis from the cube's orientation,
  their success timers cleared (episode goal count kept), the observation history's cube-to-goal error re-expressed
  for the new goal (rows @ tag^T G_old G_new^T tag). The world model never sees the goal (the task state is derived
  from its predicted states), so this changes only imagination's start distribution, the same MDP: the critic's
  targets stay consistent. Solo 1.616 it/s at it 100 (sshcb 1.623): free.
- Runs (vs sshcb s0-s3, bit-identical baselines; stop 1,948): m20_g25_s0-s3 (f 0.25, a 1.0), m20_g50_s0 / s1 (f 0.5).
- At it 557 (angle; sshcb s0-s3 2.167 / 1.892 / 1.642 / 2.092): g25 2.168 / 2.082 / 2.196 / 2.022, g50 s0 / s1 1.991 /
  2.120. Level to slightly behind (s2 0.55 rad); no goals anywhere. Weak evidence this early (a random orientation
  is ~2.2 rad from its goal).
- RESULT at it 1,114 (angle / goals / drops; sshcb s0-s3 1.301 / 1.356 / 1.241 / 1.196): g25 1.227 / 1.547 / 2.078 /
  1.933 (mean 1.70 vs 1.27), g50 s0 / s1 2.090 / 2.028: LOST, worse with the fraction. Relabeled starts near the goal
  carry the large hold-bonus gradients; with the actor's global gradient-norm clip (1.0) they likely shrink the
  far starts' rotation gradient, and the turn from ~2 rad is the skill the plateau is learning. Stopped all six.
- The world model's window is a lever in one direction already (window 6 alone: half the goals at 1,671). Longer
  windows match imagination's 32-step open loop better. Solo timing (scratchpad timing11.sh / timing12.sh, 150
  iterations, on sshcb): window 8 x 6 updates 1.617 it/s; window 10 x 6 1.474 (-9 %); window 12 x 4 1.636; window
  16 x 3 1.625 (the same step-count, 48, costs the same).
- Runs at their 20-minute points (vs sshcb s0 / s1): m20_w12b4_s0 / s1 (to 1,971), m20_w16b3_s0 / s1 (to 1,958),
  m20_w10_s0 / s1 (window 10 x 6, to 1,776).
- At it 1,114 (angle / goals / drops; sshcb s0 1.301 / 0.09 / 0.22, s1 1.356 / 0.09 / 0.16): window 12 x 4 s0 1.139 /
  0.59 / 0.22, s1 1.242 / 0.16 / 0.22; 16 x 3 s0 1.203 / 0.16 / 0.38, s1 1.086 / 0.09 / 0.12; 10 x 6 s0 1.077 / 0.12 /
  0.44, s1 1.374 / 0.09 / 0.38. All six at or ahead of sshcb (means 1.19 / 1.14 / 1.23 vs 1.33). Their hold-outs
  are over their own window lengths (not comparable).
- At it 1,671 (angle / goals / drops; sshcb s0 0.890 / 3.94 / 2.09, s1 1.007 / 2.91 / 0.72): window 12 x 4 s0 1.070 /
  **6.72** / 2.25, s1 1.033 / **6.59** / 2.88 (live 6.97 / 4.75): ahead on both seeds by +3.2 goals on average, more
  drops; 16 x 3 s0 1.274 / 1.41 / 2.62, s1 1.080 / 5.00 / 3.78 (mixed); 10 x 6 s0 1.326 / 0.31 / 0.12, s1 1.073 /
  6.12 / 3.12. RESULT window 10 x 6 at its 20-minute point, it 1,776: s0 0.69 / 0.38 (no takeoff yet), s1 8.59 / 3.59.
  Launched m20_w12b4_s2 / s3 (to 1,971) for a 4-seed read.
- RESULT at the 20-minute points (quick goals / drops; sshcb at 1,948 s0 9.16 / 2.34, s1 8.75 / 1.84): window 12 x 4 at
  1,971 s0 9.78 / 1.66, s1 9.75 / 1.97 (mean 9.77 vs 8.96: +0.8 goals, fewer drops); 16 x 3 at 1,958 s0 4.00 / 3.41,
  s1 6.25 / 1.94 (LOST). The 12 x 4 lead at 1,671 (+3.2) shrank: training-episode goals (the log's ep_goals) put it
  ~100-150 iterations ahead of sshcb (at 1,900: 1.09 / 0.74 vs 0.68 / 0.52), the quick eval at 1,671 overstated it.
  A real but moderate gain at no cost: adopt pending seeds 2 / 3.
- Next on window 12 (stops estimated; to be timed solo): m20_w12b3_s0 / s1 (window 12 x 3 updates: ~-11 % per
  iteration, ~2,150 in 20 minutes), m20_w12h1_s0 / s1 (12 x 4 with the head on every batch: +4 % cost, ~1,884;
  head/2 raised drops before). Reference evals of the sshcb and 12 x 4 final checkpoints running.
- REFERENCE evals (64 worlds x 2,000 steps, eval seeds 0 / 1; goals / drops): sshcb at 1,948 s0 8.79 / 2.02 | 9.07 /
  2.79, s1 8.88 / 2.13 | 8.16 / 2.13, s2 6.75 / 1.88 | 6.09 / 2.30, s3 8.34 / 2.25 | 8.23 / 3.16: 4-SEED MEAN 8.19 /
  7.89 goals, 2.07 / 2.60 drops (release 13.59 / 13.97, 1.66 / 2.46). Window 12 x 4 at 1,971 s0 9.07 / 1.34 | 9.54 /
  1.83, s1 9.63 / 1.66 | 9.07 / 2.27: mean 9.35 / 9.31 goals, 1.50 / 2.05 drops vs sshcb s0 / s1 8.84 / 8.62, 2.08 /
  2.46. 12 x 4 is ahead on goals and drops; ~68 % of the release's goals.
- World-model update vs batch (scratchpad prof_wmb.py, GPU shared with 6 runs: ratios only): window 12 at batch
  1,024 / 2,048 / 4,096 costs 8.4 / 8.8 / 8.6 us per sample-step with the head: the world-model update is
  throughput-bound (unlike the latency-bound actor update), so fewer, larger batches save nothing.
- Data per iteration: 2.5 simulator steps per world (utd 0.4), ~120 ms of CPU per iteration for 1,024 worlds behind
  a ~610 ms learner step (--overlap): 2-4x the fresh data would still be hidden. Each transition is sampled ~40x
  by the world model over its ~400 iterations in the replay (4 x 2,048 x 12 per iteration of 1,000 x 1,024), and
  the model memorizes (hold-out ~10x its training loss). 2,048 worlds lost earlier (one seed, old base, inside seed
  noise; its hold-out was 20 % lower). Next when slots free: 2,048 worlds on 12 x 4 (timed solo first).
- At it 1,114 (angle / goals / drops): 12 x 4 s2 1.534 / 0.00 / 0.16 (sshcb s2 1.241: behind), s3 1.108 / 0.16 / 0.34
  (sshcb s3 1.196: ahead); 12 x 3 s0 1.357 / 0.03, s1 1.593 / 0.06 (12 x 4 s0 / s1 1.139 / 1.242: behind on both,
  stopped: fewer world-model updates cost more than their ~9 % more iterations buy); 12 x 4 with the head on every
  batch ("w12h1") s0 **1.029** / 0.59 / 0.47, s1 **1.217** / 0.12 / 0.22: ahead of 12 x 4 on both seeds.
- In the 12 x 3 slots: m20_w12h1n2k_s0 / s1 (w12h1 + `--num_envs 2048`, to 1,884 assuming the collection stays
  hidden; to be timed solo).
- RESULT window 12 x 4 on seeds 2 / 3 at 1,971 (quick goals / drops): s2 2.41 / 1.69 (sshcb s2 6.47), s3 8.75 / 1.97
  (sshcb s3 8.91). 4-seed quick mean 7.67 vs sshcb's 8.32: the s0 / s1 gain does not hold; seed 2 took off late.
  w12h1 at 1,671: s0 0.981 / 8.25 / 3.19, s1 0.988 / 4.03 / 1.75 (w12b4 6.72 / 6.59, sshcb 3.94 / 2.91): mixed.
- Takeoff iterations (first log point where training-episode goals, averaged over 150 iterations, exceed 0.2; s0-s3):
  macmimic30 1,450 / 1,500 / 1,650 / 1,400 (mean 1,500); stagger 1,450 / 1,250 / 1,400 / 1,550 (1,412); sshcb 1,700 /
  1,650 / 1,650 / 1,500 (1,625); w12b4 1,450 / 1,550 / 1,850 / 1,450 (1,575); w12h1 s0 / s1 1,400 / 1,550. In time:
  stagger at 1.254 it/s takes off at ~18.8 min, sshcb ~16.7, w12b4 ~16.0. sshcb's 30 % speed costs ~200 iterations
  of takeoff, window 12 x 4 wins back ~50 (inside seed noise). Every recipe takes off at ~16-17 minutes, leaving
  3-4 minutes to climb to 13.6 (macmimic30 needed ~750 iterations, 10 minutes, from its takeoff to ~14).
- Discount: gamma 0.99 (horizon ~2 s at 50 Hz), never varied.
- Amplitude-matched correlated noise (the rho test's open item): `--action_noise 0.266 --action_noise_rho 0.8`
  moves the EMA-filtered targets as far as white 0.5 (simulated: 0.2104 vs 0.2098 std), with ~5-step coherence
  (colored-noise exploration). Runs m20_w12ou_s0 / s1 on window 12 x 4 (to 1,971; paired with w12b4 s0 / s1).
- REFERENCE window 12 x 4 s2 2.72 / 1.76 | 2.23 / 1.83, s3 8.98 / 1.85 | 8.84 / 2.46: 4-SEED MEAN 7.60 / 7.42 goals,
  1.65 / 2.10 drops (sshcb 8.19 / 7.89, 2.07 / 2.60): fewer drops, ~0.5 fewer goals (seed 2). Not adopted for goals.
- RESULT w12h1 (head on every batch) at its 20-minute point, it 1,884: s0 8.88 / 2.12, s1 6.12 / 2.38 (w12b4 at 1,971
  9.78 / 9.75): LOST (its 4 % cost is not paid back).
- At it 1,114 (angle / goals / drops): matched correlated noise on 12 x 4 s0 1.161 / 0.31 / 0.31, s1 1.106 / 0.16 / 0.06
  (w12b4 1.139 / 1.242: level to ahead); 2,048 worlds on w12h1 s0 1.356 / 0.03, s1 1.205 / 0.09 (w12h1 1.029 / 1.217:
  behind on s0). Its collection (~300 ms with the GPU shared by 4 runs) stays behind the learner (~1,500 ms).
  Launched m20_w12ou_s2 / s3 (seed 2 is the late one).
- RESULT matched correlated noise on 12 x 4 at 1,971: s0 9.06 / 2.19, s1 6.16 / 2.25 (w12b4 9.78 / 9.75; training
  goals at 1,900 1.28 / 0.65 vs 1.09 / 0.74): neutral. 2,048 worlds on w12h1 at 1,671: s0 5.34 / 3.22, s1 4.03 / 3.44
  (w12h1 8.25 / 4.03; training goals at 1,700 0.39 / 0.33 vs 0.69 / 0.25): no gain.
- RESULT matched correlated noise on seeds 2 / 3 at 1,971: 5.88 / 2.03, 4.81 / 3.12 (w12b4 2.41 / 8.75): 4-seed quick
  mean 6.48 vs w12b4's 7.67: LOST. White noise stays.
- The per-iteration levers are exhausted; a pure speedup (same math) converts straight into goals after the takeoff
  (~1.7 goals per 100 iterations over sshcb's 4 seeds from 1,671 to 1,948), so ~15-18 % more iterations would bring
  sshcb near 13.6.
- Upper bound of a fused hand-kinematics kernel (scratchpad prof_nofk.py: HandKinematics.forward replaced by a
  near-free stand-in of the same shapes, traced under mx.compile; GPU shared, ratios): actor update 1,074 -> 733 ms
  (-32 %), world-model update 176 -> 146 ms (-17 %): ~-23 % per iteration.
- New `--fk_grad analytic` (kinematics.set_analytic_vjp; tests/test_dex_fk_vjp.py): HandKinematics.forward as one
  Metal kernel (one thread per sample walks the 28 bodies parent-first; the recursion's values to float rounding) with
  a closed-form gradient: a small rotation dq_j turns joint j's subtree rigidly about its world axis z_j through its
  anchor o_j, so dP_b = z_j x (P_b - o_j) dq_j, dR_b = [z_j]x R_b dq_j, and the velocities' V_b = sum_k z_k qd_k x
  (P_b - o_k), W_b = sum_k z_k qd_k give qd's gradient and the second-order terms (the subtree's own velocity terms
  turn; its points move under the parent's angular velocity). Every subtree sum is one matmul with a joint x body
  subtree mask; the VJP reads only the forward's outputs. Equal to autodiff to 2e-6 (gradients up to 12); a 1 %
  perturbation is caught. Actor update 671 -> 520 ms (-22.5 %; the stand-in 463), world-model update 100 -> 91 ms.
  The closed-form gradient alone (recursion forward) gave 676 -> 573.
- Training (sshcb, 150 iterations, GPU shared with 2 runs): 0.689 -> 0.796 it/s (+15.4 %).
- SOLO timing (quiet GPU, 150 iterations): sshcb 1.619 -> 1.804 it/s with `--fk_grad analytic` (+11.4 %: 2,165
  iterations in 20 minutes instead of 1,943). Full suite: 137 passed.
- Verification: scratchpad solo20.sh runs sshcb + `--fk_grad analytic --max_hours 0.3333` alone on the GPU on seeds
  0-3 (m20fk_solo_s*), then the reference eval of each last checkpoint.
- RESULT solo 20 minutes, sshcb + `--fk_grad analytic` (reference, eval seeds 0 / 1; goals / drops): s0 (2,165 its)
  8.77 / 1.62 | 8.95 / 1.55, s1 (2,166) 6.68 / 0.82 | 7.59 / 1.15, s2 (2,136) 9.00 / 1.62 | 9.77 / 1.36, s3 (2,031: the
  Mac was busy, 1.36-1.64 it/s at times) 6.40 / 1.43 | 6.45 / 2.11. 4-SEED MEAN 7.71 / 8.19 goals, 1.37 / 1.54 drops
  (release 13.59 / 13.97, 1.66 / 2.46; sshcb's shared runs at 1,948: 8.19 / 7.89, 2.07 / 2.60): goals level, drops
  lower; the takeoff's seed noise swamps the ~10 % more iterations (s0 took off later than its sshcb run).

### Detailed profile of the 20-minute recipe (2026-11-26; quiet GPU unless noted)

- Component costs inside the actor update (scratchpad prof_ablate.py: each piece replaced by a near-free stand-in of
  the same shapes, traced under mx.compile; batch 1,536, `--fk_grad analytic`): full 214 ms; world-model MLP -73
  (34 %), reward -28 (13 %), kinematics -22 (10 %), termination head -15 (7 %), geometry inputs -13 (6 %), critic
  context -10.5 (5 %), goal logic -6 (3 %), observation + noise -2; all stand-ins 45 ms (the loop, actor, rest).
  Policy batch 384 / 768 / 1,536 / 3,072: 122 / 147 / 214 / 361 ms = ~97 ms latency + 0.087 ms per start.
- World-model update (prof_wm_ablate.py; window 8, 2,048): 41.0 ms without the head, of which the MLP's forward +
  backward 31.7 (77 %), Newton-Schulz 5.0 (bf16 saves 0.8, 3 steps 2.0), geometry 2.0; the head +8.6 (its features
  3.4, its update 5.2). The MLP runs at 4.15 TFLOPS effective at 2,048 rows (4.77 at 16,384); a bf16 GEMM
  (2,048 x 768) x (768 x 768) 4.75, (16,384 x 768) 6.91; hw peak 7.28: ~57 % of peak, near the shapes' ceiling.
- Per iteration (sshcb + fk): 6 world-model updates 277 ms (50 %), actor update 214 (38 %), critic fit 69 (12 %) =
  560 ms vs the measured 554 (1.804 it/s): the learner job is the critical path (the main thread's collection, 117
  ms, waits ~436 ms). World-model MLP work alone (training 190 + imagination 73) is ~47 % of the iteration.
- Metal System Trace of live training (xctrace, 4 s; scratchpad gpu_busy.py / cpu_in_gaps.py): GPU busy 91.3 %;
  once per iteration a ~40 ms stretch with 5-7 gaps of 4-9 ms. CPU samples in the gaps: the learner thread in MLX's
  eval_impl (graph walk) and compile_replace (each compiled call replays its graph as new nodes) - the job built one
  graph (6 world-model updates + actor + 12 critic steps) and evaluated it at the end, so the GPU waited while the
  CPU built and walked it.
- FIX (exact): mx.async_eval after each world-model update (train.py's job) and after the actor update and each
  critic epoch (Learner.policy_update): the GPU starts on each piece while Python builds the next. The same
  operations: a 150-iteration run is bit-identical in every logged value. Job 557.5 -> 524.6 ms (prof_job.py);
  training 1.804 -> 1.876 it/s solo (+4.0 %; +15.9 % over sshcb's 1.619: ~2,250 iterations in 20 minutes). Re-trace:
  GPU busy 95.4 %; the rest (~15 ms per iteration) is eval_impl walking the actor update's graph. Suite: 137 passed.

### 25 minutes (2026-11-26: can the release's numbers be hit in 25 minutes?)

- The exact speedups help the full recipe more (its world-model training keeps the gradient through the
  kinematics): solo, 150 iterations: `macmimic30 --stagger_starts` 1.296 it/s (with async_eval; 1.254 before),
  + `--fk_grad analytic` 1.464 (+16.8 % over macmimic30's 1.254). 25 minutes = ~2,195 iterations, ~97 % of the
  30-minute run's 2,257 (13.93 / 14.02 goals), and stagger moved the takeoff ~90 iterations earlier (+34 % goals at
  1,671 over 4 seeds).
- Verification: scratchpad solo25.sh: `--preset macmimic30 --stagger_starts --fk_grad analytic --max_hours 0.41667`
  alone on the GPU, seeds 0-3 (m25_solo_s*), then the reference eval of each last checkpoint.
- RESULT seed 0 (m25_solo_s0): stopped at it 2,187 after 25.00 min; quick evals 557 / 1,114 / 1,671 / 2,187: 0.06 /
  0.56 / 10.28 / 15.00 goals (the takeoff by ~1,400, earlier than any 20-minute run); reference 14.98 / 1.24 | 15.02 /
  1.41: BEATS the release on goals and drops. Seeds 1-3 not run (one seed judged enough for the release).
- New preset `macmimic25` = macmimic30 + `--stagger_starts --fk_grad analytic` (tests/test_dex_presets.py).

## Open hypotheses / next experiments

25 MINUTES REACHED with `macmimic25` (one seed); 20 minutes not reached (best: ~8 goals, 55-60 % of the release, with
the takeoff at 16-17 minutes in every recipe tried). What is left, from the detailed profile above:

1. More exact speed (the same math): fuse the imagined step's small operations (reward 28 ms, termination head 15,
   geometry 13, context 10, goal logic 6 of a 214 ms actor update) into kernels with closed-form gradients, as done
   for the kinematics (up to ~6 % of an iteration); start the next iteration's first world-model update before the
   previous job ends (the GPU is idle ~4.6 %).
2. Cheaper optimizer steps: Newton-Schulz in bf16 and 3 steps instead of 5 (~3 %); 2 critic epochs (~4 %, neutral on
   two seeds).
3. The world-model MLP is ~47 % of an iteration at ~57 % of the GPU's bf16 peak: only less arithmetic (a smaller or
   shallower model) would cut it, and the narrower models tried lost per iteration.
4. Seed variance of the takeoff (+-300 iterations) dominates any 2-seed comparison: judge on 4 seeds, by the
   takeoff iteration of the training log as well as by the final evaluation.

## Hand 1 cube reorientation (2026-11-26: all three Dex-Supermimic tasks on MacMimic)

Dex-Supermimic has three tasks: `hand1-reorient`, `hand2-reorient` (above) and `hand2-pen-spin`. Hand 1 is Wuji's
reorient task with its base settings (Hand 2's are overrides of it); Wuji registers no 50 Hz Hand 1 task, so the
target is Dex-Supermimic's recipe on Wuji's config (the same 50 Hz overrides as Hand 2). `--task hand1-reorient`
(train / evaluate / tools/render_dex.py); the per-hand differences are `supermimic_mlx.dex.scene.SETUPS`:
the hand (Wuji Hand 1: 21 bodies under the palm, actuators from its MJCF, ~3x weaker than Hand 2's measured gains),
root and cube poses, the wrist tag (a site on the palm), the tip / distal contact geoms (no tip-sensor geoms: 23
contact labels instead of 32), the pad / finger contact-parameter geoms, the cage's up axis (X), and the reset pitch
(about the root's own Y axis, mjlab's reset_root_state_uniform; Hand 2 pitches about world Y through its mount).

Port checks (the same three as Hand 2's):
- Scene: every compiled field and name equals mjlab's compile of Wuji's Hand 1 scene (tests/test_dex_scene.py, both
  hands). Dex-Supermimic's scenes (both hands) drop three force-only sensor groups (palm_object_contact,
  robot_contact, undesired_object_contact) that its task never reads; the port keeps Wuji's set.
- Rewards: every term equals upstream's on a 16-world x 400-step dump of Dex-Supermimic's Hand 1 task with its
  released policy (tests/test_dex_parity.py, both hands; the dump's sensors placed by name).
- The released Hand 1 policy in this simulator: 13.9 / 13.9 goals, 0.82 / 0.59 drops per world-minute (evaluation
  seeds 0 / 1; mean angle 0.880 / 0.878 rad) vs upstream's evaluator 14.51 / 13.73 goals, 0.61 / 0.54 drops (0.877 /
  0.884 rad). Drops are ~25-35 per evaluation, within noise.

First run: `--preset macmimic25 --task hand1-reorient --max_hours 0.41667`, seed 0, alone on the M4 Pro (h1_m25_s0):
the Hand 2 recipe unchanged.
- RESULT h1_m25_s0 (Hand 2's macmimic25 unchanged, seed 0, alone on the M4 Pro): stopped at it 2,276 after 25.0 min
  (1.52 it/s, faster than Hand 2's 1.46: 21 bodies instead of 28). Reference eval (64 x 2,000, seeds 0 / 1): 14.74 /
  14.93 goals, 1.38 / 1.10 drops per world-minute vs the release in this simulator 13.9 / 13.9 goals, 0.82 / 0.59
  drops: more goals (+6-7 %), nearly twice the drops. Quick evals: drops ~1.2-1.5 from it 1,500 on while goals rise
  (9.2 -> 12.7 -> 13.7 at 1,500 / 2,000 / 2,276).
- Hypothesis: Hand 1 (actuators ~3x weaker than Hand 2's) needs more iterations to learn a secure grip; the release
  trained 8,000 iterations with 2,048 worlds. Test: the same recipe for 45 min (h1_m25_long_s0; timings skewed by a
  concurrent CPU job, read by iteration), checkpoint evals every 500: do drops fall toward the release's 0.6-0.8?
- RESULT h1_m25_long_s0 (the same recipe, 45 min, 4,069 iterations at 1.51 it/s): quick evals (policy average) goals /
  drops 15.7 / 0.97 at 2,500, 17.7 / 0.78 at 3,000, 18.0 / 0.78 at 3,500, 18.3 / 0.72 at 4,000; reference eval of
  it 4,069: 18.42 / 18.84 goals, 0.52 / 0.59 drops: beats the release on both (+34 % goals; drops 0.55 vs 0.71). The
  hypothesis holds: Hand 1's drops fall with iterations; they reach the release's level between 2,500 and 3,000.
- Next: a timed 35-min run (h1_m35_s0, ~3,170 iterations) for the headline: does it beat the release on both?
- RESULT h1_m35_s0 (35.0 min, 3,194 iterations, alone except for light CPU work): reference eval 17.20 / 18.02 goals,
  1.20 / 0.75 drops (it 3,000: 17.48 / 16.88, 0.94 / 0.96): more goals than the release but still more drops. Drops
  pass below the release's (0.82 / 0.59) only after ~3,500 iterations; the 45-min run's 4,069 is the first
  checkpoint that beats it on both. Hand 1 headline (one run, as Hand 2's): 45 min, 18.42 / 18.84 goals, 0.52 / 0.59
  drops vs the release's 13.9 / 13.9 and 0.82 / 0.59 in this simulator. Open: a Hand 1 lever for the grip (drops
  fall slowly from ~1.3 at 2,000 to ~0.55 at 4,000 iterations).
- Hypothesis: 2,048 worlds (the Hand 1 release's count; ours 1,024) give the world model and the termination head twice
  the drop events per iteration, so drops fall earlier; collection (~110 ms) stays hidden under the learner (~550 ms).
  Test: h1_m25_n2048_s0, macmimic25 --num_envs 2048, 45 min, compared by iteration with h1_m25_long_s0 (a concurrent
  CPU job (pen evaluations) skews its wall time).
- RESULT h1_m25_n2048_s0 (3,988 iterations in 45 min, ~2 % slower per iteration): quick evals 12.9 / 0.75 at 2,000,
  16.5 / 0.94 at 3,000, 17.4 / 0.88 at 3,500; reference eval of 3,988: 18.49 / 18.42 goals, 0.84 / 0.68 drops vs the
  1,024-world run's 18.42 / 18.84 and 0.52 / 0.59. DIDN'T HELP (one seed each): the drops are not limited by drop
  events in the data. Hand 1 stays at 1,024 worlds.

## Pen spin (Hand 2, `hand2-pen-spin`, 2026-11-26)

Ported in `supermimic_mlx.dex.pen` (plan: docs/superpowers/plans/2026-11-26-pen-spin.md). Port checks so far: the scene
equals mjlab's compile field by field; all 8 reward terms, the terminations, the controller (with freezes), the
reference equal upstream's on a 16-world x 400-step dump (<= 1.5e-5), and the critic observation (<= 1e-4); the released pen
actor in this simulator (64 worlds x 2,000 steps, seeds 0 / 1, means; upstream's evaluator in brackets):

| Mode | Clips completed / world-min | Drops / world-min | Completed | Position | Shaft | Reward / step |
|---|---|---|---|---|---|---|
| trained (curriculum 0) | 4.11 (3.86) | 1.50 (1.73) | | 1.15 (1.12) cm | 8.0 (8.2) deg | 0.190 (0.191) |
| final (curriculum 1) | 3.41 (3.44) | 6.99 (7.45) | | | | |
| play | 1.70 (1.68) | | 85 % (83 %) | | | |

Over 10 evaluation seeds the trained-mode drops average 1.66 (sd 0.43), -4 % from upstream's two seeds (2.09 / 1.36).
Upstream's pen_eval `reward_mean` was the last step's value (CPU buffer aliasing); the true means are in brackets.
- Hypotheses (Hand 1 drops after the takeoff), both compared at it 3,194 with h1_m35_s0 (17.20 / 18.02 goals, 1.20 /
  0.75 drops), run side by side (`--stop_after 3194`, wall time not comparable):
  (a) h1_fc3_s0 `--failure_clip 0.3` (upstream 0.1): imagined failures cost more, so the policy avoids risky grips;
  (b) h1_dec_s0 `--pi_lr_end_mult 1.0 --pi_lr_decay_from 2000 --pi_lr_decay_to 3200` (the 4x actor step falls to 1x
      after the takeoff; Hand 2's decays hurt because they came before it): the policy refines its grip.

Training on the pen (2026-11-27): `--task hand2-pen-spin`, presets `pen_dexsupermimic` (upstream's recipe: 2,048 worlds,
WM 3 x 2048, utd 0.4, 4x imagined velocity noise, head at it 800, 8,000 iterations) and `pen_macmimic` (the cube's
macmimic30 levers that carry over, 1,024 worlds). The bar in this simulator: the release's trained mode 4.11 clips
and 1.50 drops per world-minute (upstream's evaluator 3.86 / 1.73), play 85 % completed.
- pen_dsm_s0 (the faithful-port check: within ~20 % of the release) and pen_m_s0 (first MacMimic run, up to 4 h)
  run side by side (wall times not comparable; read by iteration).
- RESULTS at it 3,194 (reference eval, seeds 0 / 1; h1_m35_s0: 17.20 / 18.02 goals, 1.20 / 0.75 drops):
  (a) h1_fc3_s0 `--failure_clip 0.3`: 18.38 / 18.54 goals, 0.87 / 0.91 drops: more goals, fewer drops (mean 0.89 vs
      0.98): mild help;
  (b) h1_dec_s0 actor step 4x -> 1x over it 2,000-3,200: 17.74 / 17.74 goals, 0.80 / 0.68 drops (mean 0.74): the
      better drop rate, close to the release's 0.82 / 0.59 but not under it on seed 1.
  One seed each, run beside two pen trainings. Next (when the GPU is free for a timed run): (a) + (b) together, solo,
  35 min. Until then Hand 1's headline stays the 45-min run.
- RESULTS at it 8,000 (reference eval, fp32, 64 worlds x 2,000 steps, seeds 0 / 1; the release in brackets):

  | Run | trained clips / drops | pos / shaft | final clips / drops | play: clips, completed |
  |---|---|---|---|---|
  | pen_dsm_s0 (upstream's recipe, 404 min shared) | 3.77 / 3.23, 4.10 / 3.40 | 1.11 cm / 8.5 deg | 3.19 / 7.13, 3.91 / 6.91 | 1.64, 57 % |
  | pen_m_s0 (macmimic levers, 217 min shared) | 3.84 / 3.61, 3.87 / 3.23 | 1.15 cm / 10.0 deg | 3.66 / 4.59, 3.66 / 4.62 | 1.17, 35 % |
  | (release) | (4.11 / 1.50) | (1.15 / 8.0) | (3.41 / 6.99) | (1.70, 85 %) |

  The faithful-port check FAILS: upstream's recipe in this port gives 2.2x the release's drops in trained mode and
  57 % vs 85 % in play (final mode matches). Both recipes land on the same drop rate by iteration (curves within
  noise from it 500 to 8,000), so the gap sits on a path they share. The trainer's in-run evals read better (2.70 /
  2.62 drops): the trainer runs the actor's matmuls in bf16, the reference evaluator in fp32, and the rollouts diverge
  chaotically; only the fp32 two-seed evaluation is compared with the release.
  - Hypotheses: (a) a learner-side defect on the pen path (replay alignment, failure / clip-end labels, imagination's
    reference or noise, critic targets): the environment checks cover evaluation only; (b) training-seed variance
    (one seed each; the release is one sample). Test (a) first: an independent audit of the pen training path against
    upstream's (read-only), then cheap diagnostics on what it flags; (b) by a second seed only once (a) is clean.
- Meanwhile (GPU free): h1_fcdec_s0, Hand 1 macmimic25 + `--failure_clip 0.3` + actor step 4x -> 1x over 2,000-3,200,
  solo, 35 min, the timed test of (a) + (b) above.
- RESULT h1_fcdec_s0 (solo, 35.0 min, 3,192 iterations, Hand 1 macmimic25 + `--failure_clip 0.3` + actor step 4x -> 1x
  over 2,000-3,200): reference eval 17.84 / 18.31 goals, 0.91 / 0.52 drops (h1_m35_s0: 17.20 / 18.02, 1.20 / 0.75; the
  release 13.9 / 13.9, 0.82 / 0.59). Mean drops 0.71 = the release's 0.71, goals +30 %; seed 0 still above the
  release's drops. WORKED (drops -28 % at the same 35 min) but does not beat the release on both seeds: the Hand 1
  headline stays the 45-min run (18.42 / 18.84 goals, 0.52 / 0.59 drops).
- Pen gap, the audit (read-only, against upstream's runner.py / pen.py / buffer.py and the task code): no logic
  difference in the training path; a 4-world runtime check confirms the replay's time alignment. Differences found:
  (1) contacts: upstream trains in MuJoCo Warp, which gives cylinder-mesh pairs one contact; our CPU MuJoCo (MULTICCD
  on, as the scene's flags) gives the pen shaft against the fingertip meshes several (46 % of pairs, 1.46 points per
  pair); (2) precision: our trainer runs the actor and the termination head in bf16, upstream in fp32 / TF32;
  (3) imagination starts leave out the held-out worlds (upstream includes them); (4) small reset-ordering effects in
  the start sampler and the camera.
- Sensitivity checks (fp32 unless noted, seeds 0 / 1, trained-mode drops; play completed):
  | Actor | standard | bf16 actor | MULTICCD off |
  |---|---|---|---|
  | release | 1.50 (10 seeds 1.66); play 85 % | 1.24 / 2.13 | 1.71 / 3.96; play 81 / 88 % |
  | pen_dsm_s0 | 3.23 / 3.40; play 57 % | 2.70 / 4.20 | 2.67 / 2.98; play 44 / 54 % |
  Inference precision: noise. Contacts: single-point physics hurts the release and slightly helps ours; the trained
  mode drop rate is physics-sensitive and noisy, the play gap holds in both.
- Play mode is a pass/fail test of 9 clips (deterministic: no noise, randomization or camera): the release fails
  1 clip (clip 6 at 10 s, all 27 of its drops), pen_dsm_s0 fails 3 (8 at 4 s, 7 at 7 s, 0 at 12 s), pen_m_s0 5. So
  "completed" = clips passed, in ninths, and the trained-mode drops add the adaptive start sampler, which puts starts
  on a policy's failure spots. The gap: our policies have more clip segments they cannot pass.
- Hypotheses: (a) training-seed variance (which segments a run masters); (b) the multi-contact physics are harder
  to model, so the policy is optimized against a worse world model (ours does worse in its own training physics than
  in single-contact physics). Tests, side by side (not timed), compared with pen_m_s0 by iteration and by the
  final reference eval: pen_m_s1 (seed 1) and pen_m_nomccd_s0 (MULTICCD off in training, a scratch wrapper).
- Normalizer check (the release's stored running statistics vs pen_dsm_s0's, same sample counts to 3 digits): world
  model inputs (298), deltas (52), termination head (426), critic (301), actor (155) all agree per dimension within
  2x in std and 1 std in mean, except the context's friction ratio (release 1.031 +- 0.031, ours 1.081 +- 0.082).
  Ours is the mean over the 26 randomized contact geoms (log-uniform 0.35-1.4 around 0.7: theory 1.082 +- 0.084);
  upstream's matches the same mean taken over ~70 geoms of which 26 are randomized: an affine rescaling the
  normalizer removes. So the data the learner trains on matches upstream's in distribution.
- Next diagnostic: the release's world model and termination head (stored in its .pt) scored against ours on the same
  fresh windows of this simulator, and our actor trained from scratch on the release's world model + head
  (`--init_from`): which side (model or actor) carries the gap.
- RESULT (release parts scored against ours, release-wm-score-report.md in the SDD workspace): the converted release
  (actor, world model, head, critic) equals upstream's torch modules to <= 7e-5 and its 8-step loss through our learner
  equals upstream's code path (0.4137653 vs 0.4137654). On the same fresh windows (512 worlds x 400 steps per
  collecting policy, noise 0.1): (1) WORLD MODEL NOT WORSE: on a neutral policy's data (pen_m_s0's actor) ours /
  release's loss = 0.968 (95 % CI 0.943-0.996), all six state groups alike; each model wins on its own policy's
  data. (2) Termination head: as good on its own data, 1.6x the log-loss on neutral data (CI 1.22-2.11), all of it
  confident false alarms on states that do not terminate (it misses fewer real drops). (3) pen_m_s0's 768-wide
  Muon world model is 2.3-5x worse in common units than the 3 x 2048 models (its 0.5 collection noise inflates its own
  hold-out numbers 2-7x, so the logs' hold-out columns are not comparable across noise levels). Also: train.py's
  logged wm_loss is divided by the window twice (1/8 of the per-step value; hold-out column right).
- So the gap sits on the actor / head side, not in the world model. Test: pen_ftrel_s0 = upstream's recipe started
  from ALL the release's parts (`--init_from` the converted release, pi,wm,fail,critic, no warm-up phases), 1,500
  iterations, checkpoints kept: if our training keeps the release's quality, the pipeline can hold it (the gap is in
  how training gets there: head false alarms, actor learning); if it decays toward ~3.3 drops, our objective
  prefers worse policies (a remaining imagination / reward / critic difference).
- RESULT pen_ftrel_s0 at it 500 (reference eval, fp32, seeds 0 / 1): trained 3.91 / 4.01 clips, 1.36 / 2.74 drops
  (mean 2.05; release 1.50, 10-seed sd 0.43), play 81 / 88 % (the release's: it still fails only clip 6). Our
  training HOLDS the release's quality: the objective does not push a good policy toward worse ones. The gap is in
  how training from scratch gets there. Candidates: the head's off-distribution false alarms (trained in bf16 here,
  fp32 upstream), the actor in bf16, imagination starts without the held-out worlds. Next: lever 1 = upstream's
  precision layout (`--precision mixed`: world model + critic bf16, actor + head fp32) and `--imag_starts_holdout`,
  both in pen_dexsupermimic (the faithful recipe), then tested on the pen.
- Lever 1 committed (f460afb): `--precision mixed` (world model + critic bf16, actor + termination head fp32, as
  upstream's autocast layout), `--imag_starts_holdout` (imagination starts from all worlds, held-out ones included),
  both in pen_dexsupermimic. The logged world-model loss was divided by the window twice: train_log.csv / .out
  "wm" values before f460afb are 1/8 of the per-step loss (the hold-out column was right); from f460afb on both
  columns are per step.
- pen_m_nomccd_s0 stopped at it ~3,700: in-run evals (its own single-contact physics) track pen_m_s0's (drops 9.84 vs
  9.54 at 2,000, 6.09 vs 7.95 at 3,000, 7.41 vs 6.70 at 3,500): no sign the contact model drives the gap; with the
  world model's fidelity equal to the release's, (b) is dropped. Its slot: pen_mL1_s0 (pen_macmimic + lever 1).
- RESULT pen_ftrel_s0 to it 1,500 (reference eval, fp32, seeds 0 / 1): it 1,000 trained 3.63 / 3.96 clips,
  1.88 / 2.53 drops (mean 2.21), play 81 / 88 %; it 1,500 3.63 / 4.15 clips, 2.06 / 2.48 drops (mean 2.27), play
  81 / 88 %, position 0.97 / 1.00 cm, shaft 7.6 / 7.8 deg. A slight drift from 2.05 at it 500, within the release's
  seed spread (10-seed sd 0.43); play unchanged (it still fails only clip 6). Confirms: our pipeline holds a good
  policy; the gap is in reaching it from scratch. Its slot: pen_mL1_s1 (lever 1, seed 1).
- pen_mL1_s0 early in-run evals (its actor fp32 under `mixed`, so comparable to the reference eval; pen_m runs'
  in-run evals are bf16): drops 24.16 / 18.77 / 11.18 at it 500 / 1,000 / 1,500 vs pen_m_s0 26.11 / 18.47 / 14.32,
  pen_m_s1 22.66 / 20.39 / 16.01. Too early to call.
- Lever 1 so far (in-run evals, fp32 actor under `mixed`): pen_mL1_s0 drops 9.05 / 7.01 / 6.75 at it 2,500 / 3,000 /
  3,500 vs pen_m_s0 7.95 at 3,000 and 6.70 at 3,500; pen_mL1_s1 15.35 at 1,500 vs pen_m_s1 16.01. No visible effect
  yet: precision layout and imagination starts look like noise, as the inference-precision check suggested.
- Next hypothesis (h): the termination head. The release-parts score found one model deficiency: our head's confident
  false alarms on states that do not terminate (1.6x the release's log-loss on neutral data), which would truncate
  imagined rollouts and teach the actor to avoid good states. Cheap test in pen_m_s1's slot when it ends:
  pen_macmimic from scratch except the termination head initialized from the release (`--init_parts fail`); it
  trains on our data from it 0 and enters imagination at it 800, as in every run. If it tracks pen_m by iteration,
  the head's start does not matter (a freeze test would be next); if it pulls ahead, the head is the lead.
- RESULT pen_m_s1 (pen_macmimic, seed 1, 8,000 it, 215 min with 2-3 runs sharing the Mac; reference eval, fp32,
  seeds 0 / 1): trained 3.73 / 4.01 clips, 4.10 / 4.69 drops (mean 4.40), play 39 / 52 %, position 1.22 / 1.25 cm,
  shaft 9.7 / 9.8 deg. pen_m_s0: 3.84 / 3.87 clips, 3.61 / 3.23 drops (3.42), play 35 / 34 %. Two seeds both 2-3x
  the release's drops: (a) training-seed variance is DROPPED as the explanation.
- Launched pen_mrf_s0 (hypothesis h: pen_macmimic, seed 0, termination head initialized from the release).
- pen_mrf_s0 (release head init) in-run evals: 26.11 / 20.60 / 16.69 / 10.08 drops at it 500 / 1,000 / 1,500 / 2,000
  vs pen_m_s0 26.11 / 18.47 / 14.32 / 9.54 (identical to it 800, when the head enters imagination). The head's
  starting point does not matter: it retrains on our data. The direct test needs it fixed: `--freeze_head` (being
  added: no gradient steps, no normalizer updates), then pen_macmimic with the release's head frozen.
- `--freeze_head` committed (de3ee4f). pen_mrf_s0 stopped at ~it 2,200. Launched pen_mfz_s0: pen_macmimic, seed 0,
  the release's termination head frozen (weights and normalizer) from it 0, in imagination from it 800. Read: by
  iteration against pen_m_s0 (same seed, identical to it 800). If it pulls clearly ahead, our head's false alarms
  hold the policy back (fix: the head's training); if it tracks, the head is DROPPED as the explanation.
- RESULT pen_mL1_s0 (pen_macmimic + lever 1, seed 0, 8,000 it, 219 min shared; reference eval): trained 3.94 / 3.77
  clips, 3.28 / 4.05 drops (mean 3.67), play 42 / 51 %, position 1.14 cm, shaft 9.4 / 10.1 deg. vs pen_m_s0 3.42
  drops, play 35 / 34 %; pen_m_s1 4.40, 39 / 52 %. Lever 1 (upstream's precision layout + imagination starts from
  all worlds) is within seed noise on drops; play perhaps a little better. DROPPED as the explanation of the gap (kept
  in pen_dexsupermimic as the faithful recipe; not adopted in pen_macmimic for now). pen_mL1_s1 runs to 8,000.
- The release's own training config (stored in its .pt, read without torch): every hyperparameter matches
  pen_dexsupermimic (2,048 worlds, buffer 1,000, warm-up 64, utd 0.4, wm-only 500, window 8, failure frac 0.25 /
  horizon 16, 10 x 2,048 WM batches, 3 x 2,048, pi batch 1,024, horizon 32, critic 5 x 4, lr 2e-4 no decay over
  8,000, action noise 0.1, head warm-up 300, failure clip 0.1, amp, hold-out 0.1; actor AdamW betas (0.9, 0.95)),
  seed 42, 6,504 s on CUDA, common step 20,064. The pen curriculum, level = clamp((step - 40,000) / 200,000), is 0
  for the whole 8,000-iteration run (20,064 steps): training and trained mode are both perturbation-free.
- Next (performance, not root cause): is our run under-trained? pen_mcont_s0 continues pen_m_s0 (all parts, from its
  last checkpoint, no warm-up phases) for 4,000 more iterations, checkpoints kept. If the drops keep falling toward
  ~2, a longer run is the lever; if they stay at ~3.4, the plateau is the recipe's.
- RESULT pen_mfz_s0 (release head FROZEN): in-run drops 17.34 / 15.54 / 12.30 / 8.79 / 7.90 at it 1,000 - 3,000 vs
  pen_m_s0 18.47 / 14.32 / 9.54 / 9.35 / 7.95. A fixed release head changes nothing: (h) the termination head is
  DROPPED as the explanation. Stopped at it ~3,100.
- RESULT pen_mcont_s0 (pen_m_s0 continued, reference eval): +500 it trained 2.70 / 3.59 drops, play 71 / 71 %;
  +1,000 it 3.33 / 3.26 drops, play 84 / 86 % (play drops 0.33 / 0.28). And pen_m_s0's own ckpt_007000: 3.00 / 4.20
  drops, play 68 / 70 % (its it 8,000: 35 / 34 %). So the play test swings from 35 % to 86 % between checkpoints of
  one run (a 9-clip pass/fail test), while trained-mode drops stay at ~3.3 (+-0.5) in every checkpoint: more training
  does not lower them. The robust gap is trained mode's: ours ~3.3 vs the release's 1.50. On clean inputs (play) our
  checkpoints can match the release (84 / 86 % vs 85 %); under trained mode's randomization, camera, observation noise
  and failure-seeking starts they drop 2x more. Next: an eval-only ablation of trained mode's components (perfect
  camera, no dropout, nominal physics, no observation noise, uniform starts) on the release and our actors, to find
  which one the release tolerates and ours does not.
- RESULT pen_mL1_s1 (lever 1, seed 1, 8,000 it; reference eval): trained 3.56 / 3.98 clips, 3.61 / 4.20 drops (3.91),
  play 31 / 40 %. With pen_mL1_s0 (3.67): lever 1 within seed noise, confirmed.
- RESULT pen_mcont_s0 +2,000 it (10,000 in all; reference eval, seeds 0-3): trained 3.80 / 4.01 / 4.24 / 3.96 clips,
  1.90 / 2.11 / 1.45 / 1.41 drops (mean 1.72; the release's seeds 0 / 1 1.50, 10 seeds 1.66), 67-75 % completed,
  position 1.14-1.19 cm, shaft 8.8-9.1 deg: AT the trained-mode bar. Play 42-52 % at this checkpoint (position
  1.8 cm, shaft 21-24 deg). So trained-mode drops DO fall with more training (3.42 at 8,000, 3.3 at +1,000, 1.72 at
  +2,000): the 8,000-iteration runs are under-trained for trained mode, and the earlier "plateau" was read too early.
  Play still swings by checkpoint. Open: is it the extra iterations or the restart (fresh replay, optimizer
  moments, EMA)? Tests launched: pen_mcont_s1 (the same continuation of pen_m_s1, does it replicate) and pen_m16k_s2
  (pen_macmimic from scratch, --iterations 16,000, seed 2: no restart; the curriculum level stays ~0 to the end).
- RESULT robustness ablation (eval only, robustness-ablation-report.md in the SDD workspace; trained mode, seeds 0-3,
  each variant verified): the release 1.44 drops standard; ours (pen_m_s0, pen_mcont_s0 +1,000, pen_dsm_s0) 2.84-3.09.
  The ours / release drop ratio per variant: standard 2.06, perfect camera 1.74, camera without dropout 1.91, nominal
  physics 1.90, no observation noise 1.93, uniform starts 1.72. No component of trained mode explains the gap: ours
  drop ~2x more under every condition, also on clean inputs and nominal physics. It is general skill, not a missing
  robustness, consistent with under-training (the continuation's +2,000 checkpoint reaches 1.72 drops). Per-seed
  noise is large (the release's standard seeds 1.05 / 1.95 / 1.15 / 1.59): 4-seed means resolve ~0.3.
- RESULT pen_mcont_s0 checkpoints (reference eval, seeds 0-3 unless noted; it = past 8,000):
  | it | clips | drops | play completed |
  |---|---|---|---|
  | +0 (pen_m_s0) | 3.87 | 2.94 | 35 % (2 seeds) |
  | +1,000 | 3.88 | 2.84 | 85 % (2 seeds) |
  | +2,000 | 4.00 | 1.72 | 47 % |
  | +2,500 | 3.96 | 2.18 | 69 % |
  | +3,000 | 3.81 | 2.77 | 67 % |
  | +3,500 | 3.91 | 1.69 | 59 % |
  | +4,000 | 3.80 | 1.93 | 85 % (84 / 86 / 82 / 87), position 1.08 cm, shaft 8.2 deg |
  The release in the same 4-seed protocol: 4.26 clips, 1.44 drops, play 85 %. Training past 8,000 iterations lowers
  the drops from ~3 to ~2 (mean over +2,000..+4,000: 2.06) and the last checkpoint passes play like the release; still
  ~1.4x the release's drops. The restart's fresh replay (400 iterations deep), optimizer moments and EMA wash out in
  a few hundred iterations, so the gain should be the iterations: pen_m16k_s2 / s3 (16,000 from scratch) test it.
- Throughput with three pen runs sharing the Mac: ~0.53 it/s each (pen_m16k_s2: 2,350 it in 75 min), so a 16,000-
  iteration run takes ~8 h shared. The checkpoints are kept every 500: where to stop is read off the curve.
- Next hypothesis (i): the checkpoint-to-checkpoint swing (1.7-2.8 drops, play 47-85 %) is policy noise from the
  constant actor step (pi_lr_mult 4) and the 0.5 collection noise; a late anneal (actor step 4 -> 1, collection noise
  0.5 -> 0.1, linear over the last phase) should both lower and steady the drops. Test (paired with pen_mcont_s0,
  same start): pen_mdec_s0 = pen_m_s0 continued 4,000 iterations with `--pi_lr_end_mult 1 --pi_lr_decay_to 4000
  --action_noise_end 0.1 --action_noise_decay_to 4000`, in pen_mcont_s1's slot when it ends. Two knobs at once, as
  a package: ablate only if it helps.
- RESULT pen_mcont_s1 (pen_m_s1 continued; reference eval, seeds 0-3): +3,000 4.18 clips, 2.19 drops, play 57 %;
  +3,500 3.94 / 2.09, play 24 %; +4,000 3.97 / 2.29, play 85 % (84 / 86 / 82 / 86). From 4.40 drops at 8,000 to ~2.2:
  the longer-training gain replicates on a second seed (seed 0: 2.94 -> ~2.0). At 12,000 iterations the two seeds
  read 1.93 / 2.29 drops (mean 2.11), 3.80 / 3.97 clips, play 85 / 85 %: play at the release's level at the last
  checkpoint of both, drops ~1.5x the release's 1.44. Play looks bimodal: a "good" checkpoint passes the same set
  (84 / 86 / 82 / 86-87 % in both runs; the release 85 %), a bad one 24-69 %.
- RESULT (i) the late anneal WORKS. pen_mdec_s0 (pen_m_s0 continued, actor step 4 -> 1 and collection noise
  0.5 -> 0.1 over 4,000 iterations; reference eval, seeds 0-3): +2,000 3.79 clips, 1.66 drops, play 85 %; +2,500
  (actor step 2.1, noise 0.25 there) 4.02 clips, 0.83 drops [0.59 / 1.17 / 0.75 / 0.82], position 1.02 cm, shaft
  7.4 deg, play 81 % [78 / 91 / 80 / 77]. Paired pen_mcont_s0 (no anneal): 1.72 / 2.18 drops at the same checkpoints.
  Trained mode now BEATS the release in the same protocol (1.44 drops, 4.26 clips); play 81 % vs 85 %.
- So the recipe: pen_macmimic for 8,000 iterations, then the anneal over 4,000 more, in one run from scratch.
  `--action_noise_decay_from` is needed (the noise schedule starts at iteration 0 today); being added with the preset
  `pen_macmimic12k` (pen_macmimic, 12,000 iterations, both anneals from 8,000 to 12,000). The headline will be each
  run's final (12,000) checkpoint, chosen before the results, with the full checkpoint curve alongside.
- `pen_macmimic12k` committed (afcaf03). pen_m16k_s2 / s3 stopped (superseded; in-run drops at 6,500 / 5,000:
  4.55 / 3.47, tracking the 8,000-iteration runs). Launched the candidate recipe from scratch: pen_m12k_s0 / s1
  (seeds 0 / 1). Headline per run: its final checkpoint (12,000), pre-registered.
- RESULT pen_mdec_s0 checkpoints (reference eval, seeds 0-3; it = past 8,000; anneal over +0..+4,000):
  | it | clips | drops | position | shaft | play completed |
  |---|---|---|---|---|---|
  | +2,000 | 3.79 | 1.66 | 1.06 cm | 8.0 deg | 85 % |
  | +2,500 | 4.02 | 0.83 | 1.02 cm | 7.4 deg | 81 % |
  | +3,000 | 3.88 | 0.82 | 0.96 cm | 6.8 deg | 100 % |
  | +3,500 | 3.88 | 0.66 | 0.91 cm | 6.3 deg | 81 % |
  | +4,000 | 3.94 | 0.86 | 0.89 cm | 6.0 deg | 100 % (all 9 clips, every seed) |
  Release (same protocol): 4.26 clips, 1.44 drops, play 85 % (fails clip 6). The final checkpoint meets every bar:
  clips >= 3.9, drops <= 1.7 (0.86: 0.6x the release's), position <= 1.1 cm, shaft <= 8 deg, play >= 83 % (100 %).
  The anneal also steadies the run: drops 0.66-0.86 over the last 1,500 iterations (without it: 1.69-2.77).
  Confirmation from scratch (one run each, no restart): pen_m12k_s0 / s1 / s2 (pen_macmimic12k).
- RESULT the recipe from scratch: pen_m12k_s0 / s1 (pen_macmimic12k, one run each, no restart; reference eval,
  seeds 0-3). Pre-registered headline = the final (12,000) checkpoint:
  | run | it | clips | drops | position | shaft | play completed |
  |---|---|---|---|---|---|---|
  | s0 | 10,000 | 4.01 | 1.44 | 1.02 cm | 7.6 deg | 85 % |
  | s0 | 11,000 | 3.60 | 1.01 | 0.92 cm | 7.0 deg | 100 % |
  | s0 | **12,000** | **4.13** | **0.79** | **0.85 cm** | **5.6 deg** | **100 %** |
  | s1 | 10,000 | 3.90 | 1.92 | 1.06 cm | 8.2 deg | 69 % |
  | s1 | 11,000 | 4.14 | 1.33 | 0.95 cm | 7.1 deg | 100 % |
  | s1 | **12,000** | **3.93** | **0.85** | **0.87 cm** | **6.1 deg** | **100 %** |
  Both final checkpoints meet every bar (clips >= 3.9, drops <= 1.7, position <= 1.1 cm, shaft <= 8 deg, play
  >= 83 %) on the first try, and match the continuation test (pen_mdec_s0 +4,000: 3.94 / 0.86 / 100 %). Against the
  release in the same protocol (4.26 clips, 1.44 drops, play 85 %): ~0.55x the drops, 3 % / 8 % fewer clips (the
  release spins slightly faster), all 9 play clips on every seed. Wall time with 3 runs sharing the Mac: 5.83 h
  (349.6 min, 0.50 it/s); solo timing below (2.1 h).
- RESULT the third seed, pen_m12k_s2 (same protocol): 10,000 4.02 clips, 2.12 drops, play 51 %; 11,000 3.94 / 2.21,
  play 100 %; **12,000 4.07 clips, 1.13 drops, position 0.90 cm, shaft 6.5 deg, play 85 %** [82 / 88 / 83 / 86].
  Meets every bar too: 3 of 3 from-scratch runs pass at the pre-registered checkpoint. Mean of the three final
  checkpoints: 4.04 clips, 0.92 drops (0.64x the release's 1.44), position 0.87 cm, shaft 6.1 deg, play 95 %
  (100 / 100 / 85; the release 85 %). The curve says why the final checkpoint is the one to take: at 10,000 (half way
  through the anneal) the three read 1.44-2.12 drops and play 51-85 %; by 12,000, 0.79-1.13 and 85-100 %.
- Video: tools/render_pen.py --ckpt logs/dex/pen_m12k_s0/ckpt_012000 --mode play --seconds 20 --crf 26 (world 0,
  1.92 MB, mean position error 0.71 cm, no episode ended); frames checked.
- RESULT solo wall time: pen_m12k_solo_s0 = pen_m12k_s0 re-run alone on the M4 Pro (seed 0, `--task hand2-pen-spin
  --preset pen_macmimic12k`, 2026-11-27 22:53 -> 01:05; other users' jobs, not ours, were also on the Mac): **124.9 min
  (2.1 h) of training for 12,000 iterations, 1.59 it/s** (the checkpoints' own evaluations not counted, as for the cube;
  132 min elapsed with them). The run is deterministic: its train_log rows equal pen_m12k_s0's to the last digit and
  its ckpt_012000.safetensors is byte-identical, so the timed run IS the evaluated seed-0 run (4.13 clips, 0.79 drops,
  play 100 %) and the video's policy. Three runs sharing the Mac took 5.83 h each (0.57 it/s on average): each run 2.8x slower,
  but the three finished sooner together than one after another would (3 x 2.1 = 6.2 h).
- RESULT `final` mode (curriculum level 1: wrenches, bumps, freezes, reset noise, which neither policy met in
  training; reported, not gated; 64 worlds x 2,000 steps, seeds 0-3, logs/dex/ref_eval/*_final.jsonl):
  | policy | clips | drops | completed | position | shaft |
  |---|---|---|---|---|---|
  | released | 3.29 | 6.85 | 32 % | 1.35 cm | 10.6 deg |
  | ours s0, 12,000 | 4.01 | 3.06 | 57 % | 1.00 cm | 7.6 deg |
  | ours s1, 12,000 | 4.21 | 2.38 | 64 % | 0.97 cm | 7.4 deg |
  | ours s2, 12,000 | 3.57 | 4.42 | 45 % | 1.01 cm | 8.4 deg |
  | ours, mean of 3 | 3.93 | 3.29 | 55 % | 0.99 cm | 7.8 deg |
  The release's numbers match the spec's upstream evaluator values (3.38 / 3.49 clips, 7.17 / 7.73 drops, 32 / 31 %,
  seeds 0 / 1). Under disturbances neither saw, ours drops the pen half as often (0.48x) and completes 1.7x the share
  of clips: the anneal's steadier grip carries over to the harder setting.
