# DexGO on MacMimic: hill-climb record

DexGO (Li, Zhang, Zander, Meboldt, ETH Zurich, arXiv 2611.36195, 2026) reimplemented from the paper on MacMimic:
Wuji Hand 2 kinematics on a 6-DoF floating wrist (26 DoF), procedural elongated objects, a physics-checked grasp
library, MacMimic's world-model learner. The paper's numbers (MANO hand, Isaac Lab, ~48 h on one RTX 4090) are
context, not a benchmark.

## Phase 1: scene, objects, environment, grasp library (2026-11-30)

### Environment

- One MuJoCo model for all worlds: the hand, a mocap-welded free wrist, and one object body whose collision geometry
  is re-pointed per world (`geom_type`, `geom_dataid`, sizes, bounding volumes, mass, inertia, CoM through
  `mujoco.batch`); MuJoCo's constant recomputation does not refresh a mesh geom's bounding radius, so `scene.set_const`
  restores it.
- Physics 1/120 s, 6 substeps per 20 Hz control step, implicitfast + Newton, **impratio 10** (pyramidal cone): at
  impratio 1 a centred pinch on a 22 cm, 0.22 kg rod turned 13-14 deg in 1.2 s (soft-contact creep); at 10, 4 deg.
  Step time is not higher at 10 (fingers stick instead of sliding: 4.4 vs 6.6 contacts per world).
- Fingers use the paper's PD gains (stiffness 6.0, damping 0.14, randomized 5.8-6.2 / 0.127-0.156) on Wuji Hand 2's
  kinematics, with a 2.0 N m torque limit: Wuji's identified actuator model cannot hold a 0.3 kg, 32 cm object pinched
  off its CoM.
- Wrist weld solref (1/60, 0.75): a commanded 3 cm step reaches 97-98 % and a 0.06 rad step 94-96 % in one control
  step, without overshoot.
- Throughput (1,024 worlds, 12 threads, measured while another training run used the CPU, so lower bounds): ~7.4k
  control steps/s with objects held, 12.4-13.8k with a free hand.

### Grasp library

- Families: `pinch_across` (thumb against index and middle, object across the fingers), `envelop_wrap` and
  `envelop_side`. A pinch with the object along the fingers yielded 0.00-0.07 in every design tried (the curled index
  occupies the object's space) and was dropped.
- Check: hold the object, close to contact and squeeze, release under gravity, settle 0.6 s, lift 5 cm and shake
  +-20 deg about two axes for 1 s, hold 0.2 s. Accept if the settled grasp is within 2 cm / 20 deg of the release pose
  (enveloping grasps seat 12-16 deg onto the finger cage; end-heavy pinches swing 57-134 deg and are rejected), stays
  within 1 cm / 10 deg of the stored grasp through shake and hold, and keeps its contacts (pinch: thumb and one other
  fingertip, no palm; envelop: three fingers and the palm).
- Full run (regenerated after the final review, with measured coordinates and object identity): 222,456 candidates in
  824 s (270 candidates/s, 12 workers; it ran next to an evaluation of another project). MuJoCo printed 159 "Nan/Inf
  in QACC" warnings (0.07 % of candidates; it resets an unstable world, whose candidate then fails the check).
- Yield: train pinch 0.17, wrap 0.27, side 0.27; test 0.16 / 0.23 / 0.26. Pinch yield falls with length (0.27 for
  10-15 cm, 0.13 for 25-32 cm) and with the CoM offset (0.19 near the centre, 0.13 beyond 16 % of the length).
- Library files carry their split and a fingerprint of the object's parameters (`load_library(path, objects)` refuses a
  train file read against test objects, or an object whose parameters changed), and per grasp both the candidate's
  nominal grid coordinates (axial position, azimuth) and coordinates measured from the stored pose
  (`grasp_coords`: where the long axis crosses the family's grasp plane, and the roll about the long axis). The settle
  and the seeded +-5 deg wrist tilt (about hand x, which is the long axis, so itself a roll) move a grasp off its grid
  point; |measured - nominal| over the training library:

  | type | roll median / p90 / max | axial median / p90 / max |
  |---|---|---|
  | pinch | 3.6 / 12.6 / 26.4 deg | 0.21 / 0.35 / 0.84 cm |
  | envelop | 5.8 / 17.0 / 163 deg | 0.38 / 1.03 / 2.61 cm |

  (test: pinch 4.4 / 12.0 / 24.2 deg, 0.20 / 0.36 / 1.06 cm; envelop 5.6 / 16.1 / 51.8 deg, 0.38 / 1.05 / 2.63 cm).
  26 of 38,870 training grasps rolled more than 30 deg, mostly square sections held on a corner (azimuths 135 / 225 /
  315), one square by 163 deg. Phase 2's goal eligibility (R steps, T at equal roll, G pairing) is to use the measured
  values; the nominal axial sign only says which way round the object is held.
- Type-change statistics (pinch / envelop pairs within 3 cm along the measured axis and on the same side of the
  object's centre, so both hold the object the same way round), against the paper's ~90 deg mean object-to-hand
  rotation, ~30 deg mean finger change and > 70 deg maximum finger change:

  | split | pairs | rotation mean / max | finger change mean / max | nearest partner |
  |---|---|---|---|---|
  | train | 873,885 | 91.3 / 180.0 deg | 39.6 / 48.3 deg | 14.8 deg |
  | test | 288,742 | 91.3 / 180.0 deg | 40.7 / 48.1 deg | 16.4 deg |

  The gate (mean rotation >= 67 deg, mean finger change >= 22 deg) passes; without the same-side condition (pairs
  straddling the centre are held end-reversed) the means would be 106 / 108 deg. The maximum finger change (48 deg) is
  below the paper's > 70 deg.
- Where the rotation comes from: both families hold the object's long axis along hand x (pinch_along could not be made
  to work), so the object-to-hand rotation of a pinch / envelop pair is almost entirely the difference of their rolls
  about the long axis. Training pairs binned by |roll difference|:

  | roll difference | pairs | mean rotation |
  |---|---|---|
  | 0-15 deg | 83,310 | 13.9 deg |
  | 15-45 deg | 116,364 | 30.3 deg |
  | 45-90 deg | 237,378 | 66.1 deg |
  | 90-180 deg | 436,833 | 135.9 deg |

  (test: 14.3 / 31.3 / 66.7 / 135.7 deg). A grasp-type change G is therefore a change of type plus an in-hand roll
  about the long axis, the roll drawn by the random same-end pairing; the nearest partner of a pinch is only ~15 deg
  away, so the goal sampler draws a random same-end partner, not the nearest, and Phase 2's evaluation should report G
  success binned by the pair's roll difference.
- Finger change per finger (mean |delta joint| over the finger's four joints, training pairs): thumb 31.3, index 36.9,
  middle 34.5, ring 49.5, little 46.1 deg (test 31.9 / 37.8 / 35.3 / 50.8 / 47.6). The ring and little fingers change
  most: they lie straight in the pinch and curl round the object in an enveloping grasp.
- Per-object counts: no object is missing a type; 17 of 123 training and 7 of 46 test objects are thin (fewer than 8
  pinch or 32 enveloping grasps), mostly too few enveloping grasps on short or bulged objects (fewest: 1 enveloping on
  train oid 13, 1 pinch on train oid 33). Pinch grasps per object: median 76 (train) / 69 (test), enveloping 198 / 110.
  All objects are kept; goals are drawn only where the object's library makes them feasible, and evaluation reports
  the (object, goal type) pairs it skips.

## Phase 2: task, learner, smoke (2026-11-30)

Built (commits 12650ee..7244e82): the wrist-frame action and instability detection (`env.py`), the reward, drop and
success rules in NumPy and MLX (`reward.py`), the 141-value observation and the memory (`task.py`), the 15 tasks' goal
sampler (`goals.py`), the width curriculum (`curriculum.py`), the task environment and its replay record (`sim.py`), the
world-model learner (`learner.py`), `dex.train --task dexgo` (preset `dexgo_macmimic`: `pen_macmimic`'s recipe) and the
Table 1 evaluator (`evaluate.py`). Below: the goal report, throughput, the trainer's cost, a 300-iteration smoke run and
the evaluation of its checkpoint.

Caveats that go with every Phase 2 number:

- **T goals are shorter than the paper's.** The realized |d axial| has a median of 2.1-3.0 cm across the T tasks (2.2 for
  T alone, 2.3 over the test evaluation's T goals; paper: U(1, 10) cm, median 5.5), and 6-22 % of T goals are at least
  5 cm (paper: 56 %). The cause is the library's axial coverage (ruling
  T4P2-d). Our T-group numbers are not comparable with the paper's without this caveat.
- **G is a type change plus an in-hand roll.** Both grasp families hold the long axis along hand x, so the
  object-to-hand rotation of a G goal is the pair's roll difference about that axis (Phase 1).
- **Shared machine.** Measured on the M4 Pro (10 P + 4 E cores, 48 GB) while SuperGPC's `gpc_tracker` training used the
  GPU and 3-4 CPU cores, and another session's short `gpc_golden` test runs came and went. Times are lower bounds for
  solo runs. Each step below ran alone apart from those.

### Goal report

`uv run python -m supermimic_mlx.dex.dexgo.goals --library data/dexgo/grasps --split train --samples 200` (1.0 s,
167 MB): 200 goals per task on the 123 training objects, seed 0.

| task | feasible | \|d axial\| cm min / median / max | \|d azimuth\| deg min / median / max | rotation deg mean / max | finger deg mean / max | L: m mean / max, deg mean / max |
|---|---|---|---|---|---|---|
| R | 122 | 0.0 / 0.2 / 1.0 | 15.0 / 89.5 / 149.7 | 84.1 / 149.7 | 2.9 / 16.1 | - |
| T | 123 | 1.0 / 2.2 / 7.4 | 0.0 / 3.3 / 14.7 | 9.4 / 28.7 | 3.0 / 12.8 | - |
| G | 122 | 0.0 / 1.5 / 3.0 | 2.7 / 79.1 / 172.9 | 88.7 / 172.8 | 38.9 / 45.2 | - |
| L | 123 | 0 | 0 | 0 | 0 | 0.31 / 0.60, 59 / 120 |
| RT | 123 | 1.0 / 2.1 / 9.8 | 15.7 / 88.8 / 147.7 | 83.5 / 147.8 | 3.4 / 13.5 | - |
| RG | 122 | 0.0 / 1.4 / 3.0 | 15.1 / 72.2 / 149.6 | 77.5 / 149.6 | 38.8 / 46.4 | - |
| RL | 122 | 0.0 / 0.3 / 1.0 | 15.6 / 88.5 / 147.4 | 81.3 / 148.4 | 2.3 / 11.9 | 0.29 / 0.60, 55 / 119 |
| TG | 123 | 1.0 / 2.7 / 9.5 | 0.2 / 76.2 / 179.8 | 86.1 / 179.7 | 38.8 / 46.9 | - |
| TL | 123 | 1.0 / 2.1 / 9.5 | 0.0 / 4.0 / 15.0 | 9.6 / 30.1 | 3.2 / 11.4 | 0.31 / 0.59, 60 / 120 |
| GL | 122 | 0.0 / 1.5 / 3.0 | 0.8 / 72.0 / 179.1 | 81.1 / 178.2 | 38.7 / 46.5 | 0.33 / 0.60, 64 / 120 |
| RTG | 123 | 1.0 / 3.0 / 9.7 | 15.1 / 71.2 / 149.3 | 77.1 / 149.9 | 39.0 / 46.4 | - |
| RTL | 123 | 1.0 / 2.4 / 9.5 | 15.7 / 87.9 / 150.0 | 80.8 / 150.0 | 3.0 / 12.4 | 0.29 / 0.59, 62 / 120 |
| RGL | 122 | 0.0 / 1.4 / 3.0 | 15.4 / 77.0 / 149.6 | 81.8 / 149.9 | 38.6 / 47.3 | 0.31 / 0.60, 61 / 120 |
| TGL | 123 | 1.0 / 2.6 / 10.0 | 0.5 / 102.3 / 177.9 | 94.1 / 178.4 | 38.8 / 46.4 | 0.28 / 0.60, 58 / 120 |
| RTGL | 123 | 1.0 / 2.8 / 9.7 | 15.0 / 74.0 / 147.6 | 76.4 / 147.1 | 38.8 / 46.6 | 0.30 / 0.59, 59 / 119 |

(Columns: d axial and d azimuth are the start-to-target change of the measured grasp coordinates; rotation is the
object-to-hand rotation; finger is the mean |delta joint|.)

Against the paper:

- **T.** Realized |d axial| per T task:

  | task | min / median / p90 / max (cm) | >= 5 cm |
  |---|---|---|
  | T | 1.0 / 2.2 / 4.5 / 7.4 | 6 % |
  | RT | 1.0 / 2.1 / 6.0 / 9.8 | 15 % |
  | TG | 1.0 / 2.7 / 6.7 / 9.5 | 20 % |
  | TL | 1.0 / 2.1 / 5.3 / 9.5 | 13 % |
  | RTG | 1.0 / 3.0 / 6.5 / 9.7 | 22 % |
  | RTL | 1.0 / 2.4 / 5.2 / 9.5 | 12 % |
  | TGL | 1.0 / 2.6 / 5.9 / 10.0 | 16 % |
  | RTGL | 1.0 / 2.8 / 6.6 / 9.7 | 20 % |
  | paper, U(1, 10) | 1 / 5.5 / 9.1 / 10 | 56 % |

  - Goals that end more than 1 cm short of the drawn offset: 0-5 %.
  - Same-azimuth band: T and TL keep |d azimuth| <= 15 deg (paper +-15 deg).
- **R.** Azimuth changes of 15-150 deg, median 88-90 for R, RT, RL and RTL. The position stays within 1 cm (R, RL:
  |d axial| <= 1.0 cm). Both match the paper (+-1 cm, up to 150 deg).
- **L.** Distance mean 0.28-0.33 m and max 0.60 m; angle mean 55-64 deg and max 119-120 deg. The paper's U(0, 60) cm and
  U(0, 120) deg have means of 0.30 m and 60 deg. The object centre stays >= 0.42 m above the floor (bound 0.35 m) and
  within 0.8 m of the workspace centre (ruling T4P2-e).
- **G.**
  - G alone: rotation mean 88.7 / max 172.8 deg, finger change mean 38.9 / max 45.2 deg.
  - Over the eight G tasks: rotation means 76-94 deg; finger change means 38.6-39.0 deg and maxima 45-47 deg.
  - The library's training pairs (Phase 1's `pair_stats`): 91.3 / 180.0 and 39.6 / 48.3.
  - The paper: ~90 deg mean rotation, ~30 deg mean finger change, > 70 deg maximum finger change.
  - So the mean rotation matches the paper's and the mean finger change exceeds it; the maximum finger change stays
    below the paper's (Phase 1's finding).
  - G goals by |roll difference| (0-15 / 15-45 / 45-90 / 90-180 deg): G alone draws 14 / 33 / 58 / 95 goals, with
    rotation means 13.6 / 29.0 / 66.6 / 133.9 deg. R + G combinations have no 0-15 bin, because R moves the azimuth by
    at least 15 deg.
- **Infeasible objects.**
  - R and RL: oid 16. G, RG, GL and RGL: oid 36. Every other task: 123 of 123.
  - In the evaluation's training-object pass this skips three (object, type) pairs: oid 16 RL, oid 36 GL and RGL
    (3,432 of 3,444 episodes at 4 goals; ruling T5-a).
  - All 46 test objects are feasible for all seven evaluated types.

### Throughput

A scratchpad script (not committed): 1,024 worlds in train mode (Table S1 randomization, force pulses, observation
noise), uniform random actions in [-1, 1], 200 timed control steps after 20 warm-up steps, 14 MuJoCo threads; 77 s,
0.82 GB.

| | ms per control step | control steps/s |
|---|---|---|
| `DexGoTaskEnv.step` | 244 | 4,190 |
| its `DexGoEnv.step` (physics + state), timed in place on the same states | 213 | 4,810 |
| overhead: observation, reward, drop rule, goals, curriculum, resets, record | 31 (13 %) | |
| `DexGoEnv.step` alone, a fresh env without resets (94 % of the objects dropped by the end) | 100 | 10,280 |

- Random actions end episodes fast: 3,793 episodes ended in the 200 steps, 688 goals were reached at the starting
  widths, and 19 world-steps were unstable. The resets are part of the overhead.
- For comparison, Phase 1 measured ~7.4k steps/s with the objects held and 12.4-13.8k with a free hand. Random fingers
  pressing into a held object make more contacts.
- In the trainer (the policy's actions plus 0.5 noise, the preset's value then; it is 0.1 since the final fix wave),
  a control step of 1,024 worlds takes 130-140 ms (~7.3-7.9k
  steps/s). This includes the actor, the normalizers, the sanitizer and the replay write: `ms_collect` of the
  serial cost run below, per 2.5 control steps.

### Trainer timing and memory (shared GPU, lower bound)

`/usr/bin/time -l uv run python -m supermimic_mlx.dex.train --task dexgo --log_dir logs/dexgo/timing --stop_after 100
--log_every 25`: the preset's 1,024 worlds, with `--overlap`.

- **Time.** 414.5 s in all; the checkpoint's `wall_time` is 412.3 s (0.115 h).
- **First iteration.** It took 30.9 s, mostly Metal shader compilation: the same iteration took 5.9-6.2 s in the
  later `--overlap` runs, once the shaders were cached.
- **Steady rate.** 0.26-0.29 it/s, i.e. 3.4-3.9 s per iteration. Per iteration:
  - `ms_collect` 490-706: 2.5 control steps, plus drawing the next iteration's world-model batches and starts.
  - `ms_wm` ~0.1 (sampling). The first row's 131 includes a serial iteration.
  - `ms_pi` 2,788-3,195: the wait for the learner thread after collecting.
  - So the learner is the bottleneck.
- **Memory.** Peak RSS 1.97 GB at iteration 100, with the replay 31 % filled.
  - The replay takes 2,207 B per world-step: 2.26 GB at 1,024 x 1,000 steps. Its pages fill as they are written.
  - So a full run should peak at ~3.5 GB.
- **Health.** 25 unstable world-steps in 321,536 (7.8e-5 per world-step), 0 non-finite rows.
- **Curriculum.** At iteration 100: 4 tasks unlocked, T at width 6.4, the rest at 10.

### Full-size per-iteration costs (shared GPU, lower bound)

The same preset at 1,024 worlds, serial and evaluated per part: `--no-overlap --profile --stop_after 40
--log_every 10` (179 s, 1.93 GB). Values are per iteration, from the log rows at 20, 30 and 40:

| part | ms per iteration |
|---|---|
| collect: 2.5 control steps of 1,024 worlds | 326-350 (130-140 per control step) |
| world model + termination head: 6 updates of 2,048 windows x 8 steps (17 geometry passes per window) | 1,556-1,659 (259-277 per update) |
| policy + critic: 2,048 starts x 32 imagined steps; critic 5 epochs x 4 minibatches of 8,192 rows (includes the last world-model update's optimizer step) | 1,734-1,752 |
| total | ~3,650, i.e. 0.27 it/s |

- **Overlap gains nothing here.** With `--overlap` (the preset) the rate is the same, 0.26-0.29 it/s. The learner job
  (~3.3 s) dominates, and it runs slower beside the collection.
- **World count does not matter.** The smoke below ran at the same rate with 256 worlds.
- **Projection.** At 0.27 it/s, the preset's 8,000 iterations take ~8.2 h, and 24 h hold ~23,000 iterations (more
  solo).
- **The 8,000-iteration cap.** `dexgo_macmimic` inherits `iterations` 8,000, so `--max_hours 24` alone would stop
  after ~8 h. Nothing else in the preset follows `--iterations`: the cosine step-size decay runs over
  `--lr_decay_iters` 250,000, and there is no noise or actor-step schedule.
- **Phase 3 speed levers.** The policy update (~1.7 s) and the world model (~1.6 s) split the time about evenly. Task 7
  noted one candidate: 8 of a window's 17 geometry passes are of recorded states, and they could be cached.

### Smoke run

`uv run python -m supermimic_mlx.dex.train --task dexgo --num_envs 256 --iterations 300 --ckpt_every 100 --log_every 25
--failure_warmup_iters 150 --max_hours 1.0 --log_dir logs/dexgo/smoke`.

- `--ckpt_every 100` is set explicitly; the preset's is 500.
- `--max_hours 1.0` is a guard, ~3x the expected time; it did not bind.
- The lowered failure warm-up puts the termination head into imagination from iteration 150.

Acceptance: all pass.

- **Exit code.** 0, 1,051.8 s in all (1.72 GB peak RSS). 300 iterations at 0.26-0.31 it/s; `wall_time` 1,050.4 s
  (0.292 h).
- **Checkpoints.** Three, at 100 / 200 / 300, with `wall_time` 363.3 / 698.7 / 1,050.4 s (increasing). Each meta holds
  the curriculum's state: tasks, level, unlocked, win, tol.
- **Finite values.** `train_log.csv` has 13 rows, every value finite.
- **Survival.** `imag_survival` is 0.76-0.93, in (0, 1]: 0.90-0.93 after the head entered imagination.
- **Curriculum.** R, T, G and L unlocked (the four single tasks), none learned. Widths: T 8, L 8, the rest 10.

Losses and outcomes:

| iteration | 1 | 25 | 75 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|
| world model, training windows | 3.14 | 1.07 | 0.77 | 0.88 | 0.80 | 0.80 |
| world model, hold-out | 3.23 | 2.27 | 2.88 | 2.46 | 2.35 | 2.12 |
| termination head | 0.62 | 0.031 | 0.010 | 0.0065 | 0.0041 | 0.0028 |
| critic | 57.3 | 7.3 | 7.3 | 10.1 | 18.7 | 17.3 |
| policy loss | 0.22 | 11.8 | 6.7 | -4.5 | -18.3 | -29.0 |
| goals per world-minute | 12.1 | 2.8 | 1.4 | 3.7 | 6.7 | 7.8 |
| drops per world-minute | 20.3 | 13.9 | 6.5 | 7.1 | 6.4 | 5.7 |
| mean episode length (steps) | 22 | 47 | 82 | 117 | 155 | 211 |
| reward per step | -0.35 | -0.24 | -0.15 | -0.07 | 0.09 | 0.10 |

- **Hold-out gap.** The hold-out loss stays 2.6-3.7x the training loss. At 256 worlds only 26 are held out, and the
  training replay holds at most 814 steps of 230 worlds. This reads as a small replay overfitting, which the
  1,024-world runs above show less of (hold-out 1.75-1.99 against training 1.47-1.62 at iterations 40-100).
- **Goals.** Collection goals are reached at widths 8-10 under noise 0.5. They show the chain learns; they are not
  Table 1 successes.
- **Health.** 9 unstable world-steps in 208,384 (4.3e-5 per world-step), 0 non-finite rows.

### Skipped updates and instability

The learner's guards skip a world-model, head or actor optimizer step whose gradient is not finite, and the trainer
logs no count of such skips. A scratchpad wrapper (not committed) ran the preset for 120 iterations at 1,024 worlds,
with the head in imagination from iteration 40 (`--failure_warmup_iters 40`). It read the optimizers' step counters
(`MuonAdam`'s `t` advances only on finite steps) and the collection's episode outcomes. 427 s, 2.33 GB peak RSS.

- **Skips: none.** The counters show 720 of 720 world-model steps, 720 of 720 head steps and 120 of 120 actor steps.
- **Collection.** 372,736 world-steps; 3,778 episodes ended (3,745 drops, 33 unstable, no time-outs this early).
- **Instability rate.** 33 unstable world-steps, i.e. 8.9e-5 per world-step and 0.9 % of the ended episodes. Over all
  four training runs, 73 unstable world-steps in ~1.07 M: ~7e-5 per world-step.
- **Non-finite rows: 0.** No record ever held a non-finite value, so the sanitizer, the normalizers' valid-row filter
  and the guards were never exercised by a real NaN.
- **What a full run should watch.** At this per-step rate, a policy that holds objects for the full 600 steps would
  see ~4-5 % of its episodes end unstable. Those episodes go unscored by the curriculum, and their windows join the
  failure pool. Phase 3 should watch the `unstable` column as the episodes lengthen. The evaluation's rate was lower:
  0.27 % of the test episodes, at each object's own physics without pulses.

### Evaluation (shared GPU, lower bound)

`uv run python -m supermimic_mlx.dex.dexgo.evaluate --ckpt logs/dexgo/smoke/ckpt_000300`: 875.6 s in all (14.6 min,
0.53 GB). It wrote `ckpt_000300_dexgo_eval.json` and `.md`.

| pass | episodes | worlds | time | episodes per minute | drops | unstable | time-outs |
|---|---|---|---|---|---|---|---|
| test: 46 objects x 7 types x 16 goals | 5,152 | 859 | 452 s | 683 | 52.4 % | 14 | 2,440 |
| training objects: 123 x 7 x 4 (3 pairs skipped) | 3,432 | 861 | 420 s | 490 | 44.0 % | 8 | 1,915 |

- **Success.** 0.0 % by both criteria in every type and group, on the test and the training objects, as expected
  after 0.29 h. The policy holds about half of the objects for the 1,200 steps and drops the rest.
- **Worst-case cost.** A policy that holds every object without reaching its goal runs every episode to 1,200 steps:
  six rounds of ~2 min, ~12 min for the test pass, more under load. Task 9 estimated up to 28 min (test) and 46 min
  (test + train) under load.
- **Reduced sweep.** `--all logs/dexgo/smoke --goals 1 --train_goals 0`: 83.8 s for checkpoints 100 and 200, 322
  episodes each on 322 worlds. `dexgo_eval.csv` has three rows:
  - 100: 1 goal, drops 50.3 %, 0.0 everywhere.
  - 200: 1 goal, drops 49.4 %, 0.0 everywhere.
  - 300: 16 goals, drops 52.4 %, 0.0 everywhere.
  - Every row records `envs` 1,024 (the `--envs` maximum).
  - The headline line reads "no full evaluation (16 goals per pair) meets all three targets".

### The headline clock

`wall_time` (each checkpoint's meta, `checkpoints.csv`, `dexgo_eval.csv`'s `train_wall_h`) is training time.

- **Excluded:** process start, imports, the library load, the environment and learner construction, and the checkpoint
  writes.
- **Included:** the 64-step warm-up collection and the first iterations' tracing and compilation (6-31 s; see the
  trainer timing).
- In the smoke, `wall_time` was 1,050.4 s of the process's 1,051.8 s.
- **Sleep.** The clock is `time.time()`, which keeps counting while the Mac sleeps. A long run therefore runs under
  `caffeinate -ims` (no idle, disk or system sleep; `-s` holds only on AC power), as in the Phase 3 command below.
- **Resume.** After a crash, `--init_from DIR --init_parts all` continues the run in its own directory DIR (ruling I3;
  see the final fix wave below). The clock goes on from the last checkpoint's `wall_time`: the work a crashed run did
  after its last checkpoint is lost and not counted, and the replay refill after the resume is counted.

### Calls the user has not yet ratified

Calls 1-4 of the Phase 2 plan:

1. **Wrist action in the wrist frame.** `DexGoEnv(action_frame="wrist")`: `p_target = p + R (0.03 a_p)` and
   `R_target = R exp(0.06 a_r)`. The world frame stays the default, for the grasp tool.
   - Why: the paper's observation is entirely in the wrist frame. Gravity fixes pitch and roll, but not yaw, so a
     world-frame action cannot be computed from the observation.
   - Cost if wrong: one flag.
2. **Drop distance to a segment.** The drop rule measures from the object centre to the segment [anchor, C*_p] in the
   wrist frame, not to the anchor alone.
   - Why: under the anchor-only rule, a G or TG goal whose target object centre lies more than 15 cm from the start's
     could never be reached.
   - Cost if wrong: some drops are detected later along a transition.
3. **Critic contacts are indicators, not forces.** The critic gets contact flags in the simulator and predicted
   contact probabilities in imagination. It also gets the reward's Markov terms: a1, a2, the no-contact counter, the
   age and the drop distance.
   - Why: the critic only ever sees imagined states, and the world model predicts contact probabilities, not forces.
   - Cost if wrong: a 26-output force head in the world model and 26 critic inputs.
4. **World model on invariant inputs.**
   - Inputs: wrist velocities and gravity in the wrist frame; no world position or yaw.
   - The wrist's delta is expressed in the pre-step wrist frame.
   - The object's shape (7 values) goes into the context and the raw local geometry (60 values) into the inputs,
     because 123 objects share one model.
   - Cost if wrong: an ablation in Phase 3.

### Final review fix wave

The whole-branch review of Phase 2 (570acdf..858244a) found one critical issue, three important ones and minors. All
are fixed, each with a test; the cube, Hand 1 and pen presets are unchanged (ruling R2-2). The smoke, timing and
evaluation numbers above predate the wave (collection noise 0.5).

- **Collection noise 0.1 (C1, ruling C1-a).** `dexgo_macmimic` inherited the pen's constant 0.5. The pen's actions
  are filtered absolute targets; DexGO's are increments, so the noise is a random walk the policy has to cancel (~1.5
  cm per axis per step of wrist position at 0.5). The reviewer measured the per-step chance of E_t < 1 falling ~18x
  against noise 0, which would stall the tasks near width 2 and never unlock a combination. At 0.1 it keeps ~80 % of
  the noise-free rate at width 1. A 1-2 h pilot validates it before the 24 h run.
  - `--wrist_noise_mult` (DexGO only, default 1) scales the wrist's six action columns' noise against the 20 finger
    columns' (my call: a multiplier, so `--action_noise` and its schedule still set the level).
- **Imagined torque at the post-step state (I1).** Imagination's torque term was the PD law at the pre-step state; the
  simulator's `finger_tau` is the last physics substep's actuator force. It now uses x1. On the parity test's
  transitions the torque cost differs from the simulator's by 0.005 per world-step on average (max 0.011), against
  0.034 (max 0.091) at the pre-step state; the test holds it under 0.015 (max 0.05).
- **Imagined kernel widths from the curriculum (I2).** The replay's memory holds each goal's width when it started, up
  to the replay's ~25 min (several levels) ago. Imagination now takes each start's task width from the curriculum at
  the policy update (`DexGoLearner.widths`, a compiled input the trainer sets from `Curriculum.widths()`); the
  critic's sigma input sees it too. The termination head still trains on the recorded widths (its input's sigma / 10
  says nothing about a real drop).
- **The clock and resume (I3).**
  - `caffeinate -ims` in the Phase 3 command (the clock counts through sleep).
  - `--init_from DIR --init_parts all` (DexGO only) resumes a run: the live actor and the policy average, the world
    model, the termination head and the critic with their normalizers, the four optimizers' states (13.7 MB in
    `last.*` at the preset's sizes, ~10 ms to write: cheap, so they are kept), the curriculum (every world's episode
    restarts from it), the iteration count, the simulator steps and the clock (the meta's `wall_time`). Each checkpoint after a resume records
    `resumed_from` (checkpoint, iteration, wall_time, sim_steps, time).
  - Not restored: the replay (a warm-up refills it, on the clock, and the world model then trains on a short replay
    for a while), the random streams and the running episodes. `--stop_after` counts absolute iterations.
  - `--init_parts` without `--init_from` is now an error on every task (it was ignored); unknown parts are errors.
- **Log directory (M2).** A DexGO run refuses a non-empty `--log_dir` unless it resumes the run there (`--init_from`
  pointing at that directory or its `last.*`, `--init_parts all`). A resume in place keeps `train_log.csv` and
  `checkpoints.csv` up to the resumed iteration (a crashed run's later rows go) and appends; `args.json` stays and
  the resume writes `args_resumed_<time>.json`.
- **Instability by cause (M1).** `train_log.csv` adds `unstable_nonfinite`, `unstable_far`, `unstable_fast`,
  `unstable_clock` and `unstable_warning` (worlds per cause since the last row; a world counts under each of its
  causes: MuJoCo's reset after a bad value usually shows as both clock and warning).
- **Failure pool (M1).** DexGO's world-model failure windows now come only from terminations of valid records; an
  unstable world's row is terminated but invalid, masked out. Opt-in (`DexReplay(failure_valid_only=True)`), because
  the pen's unstable rows are also terminated and invalid and its sampling must stay as it was.
- **Minors.** `Curriculum.load_state_dict` validates the lengths, level range and window contents (T5); the logged
  `ep_len` leaves unstable episodes out (T8).

### Phase 3: the first full run

The plan's command is `--task dexgo --max_hours 24`, one seed, solo: spec ruling 2 gives it 24 h of solo Mac time,
so SuperGPC must not run beside it. A 1-2 h pilot of the preset's new collection noise (0.1, ruling C1-a) reads the
curriculum's widths first. The full run, on AC power:

    caffeinate -ims uv run python -m supermimic_mlx.dex.train --task dexgo --max_hours 24 --iterations 100000 \
        --log_dir logs/dexgo/p3_s0

and after a crash, the same command resumes it in place:

    caffeinate -ims uv run python -m supermimic_mlx.dex.train --task dexgo --max_hours 24 --iterations 100000 \
        --log_dir logs/dexgo/p3_s0 --init_from logs/dexgo/p3_s0 --init_parts all

- **`caffeinate -ims`.** The headline clock counts through sleep (see the headline clock above); caffeinate keeps the
  Mac awake for as long as the training process runs.
- **`--iterations 100000` (controller ruling T10-a).** The preset's 8,000 would end the run after ~8 h at the measured
  0.27 it/s, so `--max_hours 24` would never bind. Nothing else in `dexgo_macmimic` follows `--iterations`.
- **Checkpoints.** The preset's 500 iterations is one checkpoint per ~31 min at 0.27 it/s: ~46 in 24 h.
- **Evaluation.** Afterwards, `--all` with `--goals 1` (~40 s per checkpoint) or `--goals 4` sweeps them. Candidates and
  the final checkpoint then get the full `--goals 16` evaluation, the headline's: the test pass measured 7.5 min (452 s,
  the smoke's checkpoint above), up to ~28 min by Task 9's estimate for a policy that holds every object under load.
- **Plateau rule (spec ruling 2).** No gain in any group's default success over 4 h of training. It is checked on the
  sweep's rows.

#### The pilot (2026-11-30, `logs/dexgo/pilot_s0`, now the start of `p3_s0`)

1.5 h of training with the fix wave's noise 0.1, `--ckpt_every 150`, shared with codec unit tests and a prior
re-evaluation (not a timing; 0.5-0.6 it/s with light sharing, 0.83 it/s at best). Kernel widths per task (start 10;
a task is learned below 2.0):

| training h | R | T | G | L | combinations |
|---|---|---|---|---|---|
| 0.08 | 8 | 8 | 10 | 10 | locked |
| 0.30 | 6.4 | 4.1 | 10 | 5.12 | locked |
| 0.75 | 6.4 | 2.62 | 10 | 2.62 | locked |
| 1.50 | 5.12 | 2.0 | 6.4 | 2.0 | locked |

- **Ruling C1-a holds:** every single task tightens, rotation and lift reach 2.0 (one level from learned) in 1.5 h.
  Grasp change held at 10 for ~50 min before moving. The fixed-tolerance success (E < 1 for 5 steps) is still 0 for
  every task, so the sampler is uniform over the four singles.
- **Stability:** 0-2 of 1,024 worlds unstable per iteration, no non-finite rows. Drops (~1.6-2.4 per world-minute)
  outnumber completed goals (~0.5-1.8) at these widths.
- **Resume (ruling P2-b):** a deliberate in-place resume at 0.750 h continued the iteration, clock, curriculum and
  widths; the world model's loss jumped from ~1.6 to 7.8 with the empty replay and was back within ~150 iterations
  (~5 min): the cost of a crash.

**Phase 3 continues the pilot in place (controller ruling P3-a):** the directory moved to `logs/dexgo/p3_s0` and
resumed at it 2931 / 1.500 h with `--max_hours 24 --iterations 100000 --ckpt_every 300` under `caffeinate -ims`
(19:45). Same preset and code; the shared first 1.5 h and the two resume dips only lengthen the clock, so the headline
stays an upper bound and carries this footnote. Evaluations wait until the curriculum unlocks combinations with grasp
change (ruling P3-b); the run stops early once a checkpoint meets every target.

#### Contact creep and noslip (2026-11-30)

A read-only diagnosis of `p3_s0` (scratchpad scripts, not committed) found that a physics-checked library grasp held
still (zero action, the palm in an episode's uniform random orientation, gravity on, no randomization) creeps in the
hand under MuJoCo's soft contacts, even at impratio 10. Median in-hand error, position / rotation in E units (1 cm,
10 deg): 0.27 / 0.35 after 1 s, 0.9 / 1.0 after 5 s, 1.45 / 1.48 after 10 s, and 18 % of the objects fall within 10 s.
With `noslip_iterations = 5`: 0.15 / 0.13 and 2 % at 10 s; elliptic cones: 0.65 at 10 s, 0 % fell. Evaluation success
needs 5 mm / 5 deg, so creep alone uses it up in ~2 s. The paper's PhysX holds a grasp without creep.

**Change (controller ruling P3-c), a deviation from the spec's contact settings:** the DexGO scene runs MuJoCo's noslip
post-processor, `scene.NOSLIP_ITERATIONS = 5` (pyramidal cone and impratio 10 kept), in training and evaluation. It is
set in `dexgo.scene.build_model`, not in the shared `MujocoOptions`: the cube, Hand 1 and pen models are untouched
(rule R2-2). The grasp check keeps the physics the library on disk was generated with (`grasps.CHECK_NOSLIP_ITERATIONS
= 0`; `run_check` refuses any other env). With noslip, the check's lift-and-tilt shakes the light rod's enveloping
grasps more: 2 cm off centre, 20 of 24 azimuths are accepted, not 24, and the largest shake deviation is 30 deg, not
3.7. Rulings T4-a / T4-i stay as measured.

**Test** (`test_dexgo_scene.py::test_library_grasps_hold_still`, 0.6 s): 8 test-split grasps (evenly spaced objects,
one seeded grasp each) held still for 2 s drift a mean 0.037 cm / 0.32 deg (worst 0.07 cm / 0.6 deg). Without noslip,
the same 8 drift 0.31 cm / 3.7 deg. The bound is a mean of 0.3 cm / 3 deg. Ten seeded handfuls of 8: 7 pass with
noslip and none without. The 3 that fail with noslip hold an ejected object, a grasp that slides in both settings, and
a 1.6 cm slip.

**Wider measurements:** 184 test-split grasps (4 per object), nominal physics. "Dropped" means more than 5 cm from the
grasp. "Ejected" means an object leaving the hand faster than 2 m/s. "Moving" is a smooth 0.5-1.5 Hz sinusoid on each
of the six wrist action axes, amplitude 0.3: at most 9 mm and 1 deg per control step.

| contact | still: median drift at 2 s | still: dropped by 2 s / 5 s, ejected | moving: dropped by 2 s / 5 s, ejected | ms per control step, 1,024 worlds |
|---|---|---|---|---|
| pyramidal (`p3_s0`) | 0.37 cm / 4.3 deg | 1.1 % / 11.4 %, 1 | 19.0 % / 38.0 %, 10 | 118-129 |
| pyramidal + noslip 5 (`5d51319`; reverted, ruling P3-e) | 0.06 cm / 0.7 deg | 2.2 % / 5.4 %, 4 | 22.8 % / 38.6 %, 4 | 231-247 |
| elliptic | 0.48 cm / 3.7 deg | 0 / 0, 0 | 1.6 % / 8.7 %, 0 | 420 |
| elliptic + noslip 5 | 0.34 cm / 2.9 deg | 0 / 0, 0 | 1.6 % / 7.6 %, 0 | 567 |

- **Noslip stops the creep of a still grasp.** The median barely grows from 2 s to 5 s: 0.06 to 0.08 cm. Without it,
  the median grows from 0.37 to 0.81 cm.
- **Noslip does not steady a moving wrist, and it ejects a few objects.** It ejected 4 of the 184 still grasps within
  2 s, at up to ~4 m/s.
- **Elliptic cones cut the drops under motion by ~10x.** Their ~0.3 cm drift is mostly a settle in the first step:
  the library grasps were settled under pyramidal contacts.
- **Cost.** Measured as the mean `DexGoTaskEnv.step` time: 1,024 worlds in train mode, 14 threads (the trainer's),
  N(0, 0.1) actions, 32 interleaved steps per configuration in each of two runs. Noslip makes the step 1.8-2.1x as
  long: +100-130 ms per control step, +0.25-0.3 s of collection per 2.5-step iteration. `--overlap` should hide that
  behind the ~3.3 s learner job. Elliptic costs 3.3x the pyramidal step, elliptic + noslip 4.4x. All timings ran
  beside the 24-h `p3_s0` run and a GPC evaluation (load ~17-26), so they are lower bounds on speed.
- **The running `p3_s0`** imported the old scene and keeps it. An in-place resume after this commit would switch its
  physics mid-run.

##### Elliptic cone (ruling P3-e)

Training shows 55-65 % of goal attempts ending in drops, and noslip does not help a moving wrist: under the gentle
motion above, 22.8 % of the 184 grasps drop by 2 s with noslip and 19.0 % without, but 1.6 % with the elliptic cone
(7.6-8.7 % by 5 s, with or without noslip, and none ejected). MuJoCo's XML reference (`option/impratio`): impratio is
the ratio of frictional to normal constraint impedance for elliptic cones; above 1 it makes friction "harder" than the
normal force and prevents slip without raising the friction coefficient. The pyramidal approximation mixes normal and
frictional dimensions in each basis vector, and high impratio values are not recommended with it. Ruling T4-a had set
impratio 10 but kept the pyramidal cone for its cost.

**Change (controller ruling P3-e), one variable at a time:**

- `scene.CONE = "elliptic"` in DexGO's `MujocoOptions`, impratio 10 kept. The shared dataclass already had a `cone`
  field (default pyramidal), so the cube, Hand 1 and pen models are unchanged (rule R2-2); `test_dex_presets.py` and
  `test_dex_pen_train.py` pass.
- `scene.NOSLIP_ITERATIONS` back to 0 in training and evaluation. `build_model` and `DexGoEnv` keep the
  `noslip_iterations` option and take a `cone` option.
- The grasp check stays on the physics the library on disk was generated with: `grasps.CHECK_CONE = "pyramidal"` next
  to `CHECK_NOSLIP_ITERATIONS = 0`. `run_check` refuses any other env, and `tools/dexgo_grasps.py` passes both. The
  library stays reproducible, and rulings T4-a / T4-i stay as measured.

**Measured** on the scene tests' draws: test-split objects evenly spaced, one seeded grasp each (seed 0), a uniform
random palm orientation, the objects' nominal physics. The hold-still draw (8 grasps) is the noslip test's; the motion
draw has 16 grasps. "Creep" is the motion in the hand after the first 0.5 s.

| contact | held still 2 s: mean drift (worst grasp) | creep: mean (worst) | moving 2 s: dropped of 16 (of 160 in ten handfuls) |
|---|---|---|---|
| **elliptic, impratio 10 (now)** | 0.46 cm / 3.7 deg (0.70 cm / 8.3 deg) | 0.097 cm / 1.2 deg (0.20 cm / 2.2 deg) | 0 (3) |
| pyramidal, impratio 10 (`p3_s0`) | 0.31 cm / 3.7 deg (0.60 cm / 6.2 deg) | 0.20 cm / 2.7 deg (0.45 cm / 4.9 deg) | 4 (23) |
| pyramidal + noslip 5 (`5d51319`) | 0.037 cm / 0.32 deg (0.07 cm / 0.6 deg) | 0.014 cm / 0.13 deg (0.04 cm / 0.3 deg) | 3 (22) |

- **Held still, an elliptic grasp settles, then creeps about half as fast as a pyramidal one.** The 8 grasps' mean
  drift is 0.26 cm / 2.5 deg after one control step, 0.40 cm / 3.1 deg at 0.5 s and 0.46 cm / 3.7 deg at 2 s; with the
  pyramidal cone it grows steadily from 0.03 cm to 0.31 cm. The settle is the library's: its grasps were settled under
  the pyramidal cone. Over ten seeded handfuls of 8 (80 grasps), the median creep is 0.085 cm / 1.4 deg (pyramidal
  0.24 cm / 2.5 deg) and none drops (pyramidal 2, noslip 2).
- **Under the gentle motion the elliptic cone drops 5-8x fewer.** Ten handfuls of 16: 2 / 2 / 3 of 160 dropped by
  1 / 1.5 / 2 s, against 5 / 16 / 23 with the pyramidal cone. A 1 s test cannot tell the cones apart, so the motion test
  runs 2 s.
- **Tests** (`test_dexgo_scene.py`, 9 tests, ~3 s):
  - `test_model_layout` asserts the elliptic cone, impratio 10 and noslip 0, and that `build_model` still builds the
    pyramidal cone with noslip on request.
  - `test_library_grasps_hold_still` (0.6 s, the 8 grasps): no drop, mean drift below 0.6 cm / 5 deg, mean creep below
    0.15 cm / 2 deg. The pyramidal cone fails the creep bound (0.20 cm / 2.7 deg). Of ten seeded handfuls, the creep
    bound passes 6 with the elliptic cone and none with the pyramidal; one object turning in the hand (up to 95 deg) is
    enough to break a mean of 8.
  - `test_library_grasps_follow_gentle_wrist` (1.9 s, the 16 grasps): at most 1 drop. The elliptic cone drops none,
    the pyramidal 4.
  - Both library tests fail with the pyramidal cone patched in, and skip if `data/dexgo/grasps/test` is absent.
  - `test_dexgo_sim.py::test_drop_ends_episode` now steps an open hand up to 80 steps, not 40. With the elliptic cone,
    world 0's object slides out of the open fingers while still touching 4-5 links, and it passes the 15 cm drop
    distance at step 45 (step 5 with the pyramidal cone).
- **Cost.** Mean `DexGoTaskEnv.step` time: 1,024 worlds in train mode, 14 threads, N(0, 0.1) actions, 48 steps per
  configuration interleaved in blocks of 8, four runs.

  | contact | ms per control step | physics (`batch.step`) |
  |---|---|---|
  | pyramidal | 75-79 | 61-64 |
  | **elliptic (now)** | 236-250 | 223-237 |
  | pyramidal + noslip 5 (one run) | 141 | 126 |

  - The elliptic step is 3.1-3.2x the pyramidal one (+160-170 ms) and 1.7x `5d51319`'s.
  - Per training iteration (2.5 control steps), collection grows by ~0.40-0.43 s. The trainer's serial `ms_collect` of
    326-350 ms (130-140 ms per control step, measured under load) would become ~0.73-0.78 s, still under the ~3.3 s
    learner job that `--overlap` hides it behind. Whether the longer CPU burst slows the learner was not measured.
  - No training ran. The Mac was otherwise running Chrome, `fseventsd`, `syspolicyd` and OrbStack (load average
    13-21), and during two runs another session's short `b3.py` jobs (~150-220 % CPU).
- **Not changed:** the grasp library, generated and settled under the pyramidal cone. An in-place resume of `p3_s0`
  would switch its physics, and its pyramidal-trained checkpoints are now evaluated under elliptic contacts.

#### Debugging the plateau (2026-11-30, the user: "Debug dexgo")

`p3_s0` (pyramidal cone, impratio 10) plateaued from 1.5 h: R 5.12, T 2.0, G 6.4, L 2.0, nothing learned. Evidence from
read-only probes on its full state (it 5400; scripts kept in the session scratchpad):
- **Symptom.** A scripted wrist servo with the fingers held matched or beat the actor on T and L; the plateau widths
  were what wrist alignment alone achieves. 55-65 % of goal attempts ended in a drop.
- **World model.** One-step R2: wrist position 0.995, rotation 0.988, finger joints 0.64, object in-hand position
  0.41, in-hand rotation 0.13, roll about the long axis 0.02. Finger command -> in-hand roll: sign agreement with the
  simulator's finite differences at chance (0.47-0.58), magnitude 4-7x too large by 32 steps; wrist -> wrist 1.00.
- **Contacts.** Under a gentle wrist motion (0.5-1.5 Hz, <= 9 mm and 1 deg per step) 23 of 160 library grasps dropped
  within 2 s with the pyramidal cone, 22 with noslip, 3 with the elliptic cone. MuJoCo documents impratio as an
  elliptic-cone setting and advises against high values with pyramidal cones; ruling T4-a had kept the pyramidal cone
  for its cost. Commit 043e3eb switched DexGO to the elliptic cone (ruling P3-e; 3.1-3.2x the step cost, hidden under
  the learner).

**Result (fresh pilot `p3e_s0`, solo, same code otherwise):**

| at 1.5 h | R | T | G | L | learned | unlocked | drops / world-min |
|---|---|---|---|---|---|---|---|
| pyramidal (`p3_s0`) | 5.12 | 2.0 | 6.4 | 2.0 | 0 | 4 | ~2.0 |
| elliptic (`p3e_s0`) | 2.62 | 1.4 | 5.12 | 1.0 | 2 (T, L) | 5 (TL at 5.12) | ~1.0 |

The same probes on the elliptic pilot: roll R2 0.02 -> 0.14, in-hand rotation 0.13 -> 0.19; open-loop in-hand
rotation error below no-change up to 4 steps (still worse at 32); the actor beats the wrist servo on every task and
48 % of R attempts now remove >= 30 deg (18 % before). **What did not hold:** the stated mechanism ("independent slips
drown a small finger signal"). Paired rollouts show the fingers cause most of each step's roll, but discontinuously
(a finger move triggers or prevents a slip; heavy-tailed, median 0.4-0.55 deg, p99 6-10 deg); finger -> roll sign
agreement stays near chance at every horizon under both cones. The elliptic cone cut the tails and the drops, which was
enough for R to start; the world model still fits in-hand roll poorly. Remaining limits at 1.5 h: R is bimodal (about
half the attempts rotate; successful ones end at E ~ 2.1 with ~12 deg left and P ~ 0.8 from jittery fingers); G gets
no regrasp (~90 deg in-hand error throughout; the data hold >= 45 deg rolls in 1.8 % of 32-step windows, G needs a
median 78 deg). Phase 3 continues `p3e_s0` in place for 24 h (ruling P3-g).

##### The collapse after 7.6 h and the wide kernel (ruling P3-h)

A 12.8-hour run collapsed after 7.6 h into clench-and-hold. The curriculum had narrowed the goal-kernel widths to
0.5-0.7, and the kernel exp(-E^2 / 2 sigma^2) has almost no slope at the errors the rows typically have (E ~ 7-30).
At sigma 0.5 / 0.7 the slope d r / dE at E = 7 is 7.7e-42 / 2.8e-21. This learner's actor follows the reward's
gradient through imagined rollouts (the paper uses PPO), so once rows leave the narrow basin it feels no pull towards
the goal. The cover/contact and drop terms and the critic's bootstrap take over, and holding on tightly is what they
pay for.

A probe on the collapsed state showed that a kernel of width 4 restores a coherent, goal-led actor gradient: the kernel
gives 0.59-0.93 of the actor gradient, and the cosine between half-batches is 0.61-0.81. The narrow widths still give
the near-goal rows the most slope.

Ruling P3-h: add a wide kernel beside the paper's rather than replace it. The flag `--goal_kernel_wide W` is DexGO
only (an error on the other tasks) and defaults to 0, which is off and gives the paper's reward exactly (bit for bit,
tested). With W > 0 the goal term is

    r_goal = (exp(-E^2 / 2 sigma^2) + exp(-E^2 / 2 W^2)) / 2

with the same maximum of 1 at E = 0, and sigma still the curriculum's width of the task. It is one function,
`reward.goal_kernel` (NumPy and MLX), so the simulator's reward (`DexGoTaskEnv(goal_kernel_wide=W)`) and imagination's
(`DexGoLearner(goal_kernel_wide=W)`, a constant of the compiled update) use the same W. The trainer passes the flag to
both and prints the value each side got.

At W = 4 the wide half's slope is 0.047 at E = 7, 0.014 at E = 10 and 4e-4 at E = 15. Beyond E ~ 15 it fades too.

The flag does not change the curriculum's success test (E < width for 5 steps), the evaluation (`eval_ok_np`), or E
itself. **This deviates from the paper's reward.** It is off by default, and a run that sets it is not the paper's
recipe.

A resumed run may switch the flag on or change it: `--init_from DIR --init_parts all --goal_kernel_wide 4`.
`resume_dexgo` compares only the checkpoint's task, so a changed reward flag is not refused. The new value is recorded
in `args_resumed_*.json` and in the new checkpoints' meta, while `args.json` keeps the first run's (tested in
`test_dexgo_resume_in_place`). The critic carries over values learned under the old reward and refits to the new one.
The termination head models drops, not reward, and is unaffected.

Not yet run: the flag's effect on training has not been measured.

##### Policy crashes and the instrumentation (ruling P3-i, 2026-12-01)

`p3e_s0` (elliptic cone, the paper's reward) crashes abruptly twice and then partly recovers. Within about 100
iterations the imagined objective (`pi_loss`) jumps from about -10 to above 0, the simulator reward turns negative and
goals reached fall to about 0. From its `train_log.csv` (a line every 50 iterations):

| crash | before | onset | worst | recovered |
|---|---|---|---|---|
| 1 | it 9550, 4.82 h: pi_loss -9.3, reward 0.040, goals 0.49 / world-min | it 9700-9750, 4.90-4.92 h: pi_loss -1.2, -0.15; reward < 0 | it 9950, 5.02 h: pi_loss +1.35; goals 0.01-0.06 | it 10100, 5.10 h: pi_loss -7.7, goals 0.38 |
| 2 | it 11750, 5.93 h: pi_loss -17.3, reward 0.075, goals 0.74 | it 11800-11850, 5.96-5.99 h: pi_loss -5.0, +0.51; v_loss 4.18 (1.1-2.2 before) | it 12050, 6.09 h: pi_loss +2.0; goals 0 | it 12450, 6.30 h: pi_loss -12.1, goals 0.27 |

In `checkpoints.csv` (a row every 300 iterations) a width changed in the interval before each crash: RTL 2.62 -> 2
between it 9300 and 9600; RT 1 -> 0.7 between 11400 and 11700 (and RTL 1 -> 0.7 between 11700 and 12000). At that
granularity the change cannot be placed before or after the onset.

Two mechanisms are candidates, and they predict different signatures:
- **(a) heavy-tailed drop gradients.** 1 % of the rows carry 96-99 % of the drop term's gradient (from the termination
  head's p_fail). This predicts a spike in the actor's gradient norm and in the drop part before the crash.
- **(b) the critic after a width change.** The critic takes sigma as an input and may extrapolate at a new width. Its
  bootstrap is about 77 % of the objective, so it would steer the actor. This predicts a width change, then a jump in
  the bootstrap and in the value at the starts.

Ruling P3-i: instrument before fixing. The training math is unchanged. Tiny runs at the test fixtures' sizes give
bit-identical checkpoints and logs before and after the change: DexGO actor | learner and sequential in fp32, DexGO in
bf16, and the pen, macmimic25 and Hand 1 presets.

New `train_log.csv` columns (DexGO only, at the end). Each holds the logged iteration's policy update, like `pi_loss`,
so a crash hunt needs a small `--log_every` (each line adds a hold-out world-model loss):
- `pi_gradnorm`: the actor's global gradient norm before clipping (clipped at 1.0).
- `imag_kernel`, `imag_cover`, `imag_reg` (torque and smoothness), `imag_drop`: the imagined objective by reward term,
  each the mean over the starts of the term's discounted, survival-weighted sum along the rollout (the lambda-return's
  weights when `pi_lam` < 1).
- `imag_boot`: the critic's bootstrap at the horizon. With the four above it sums to -`pi_loss` (tested to 1e-5
  relative; measured below 1e-7).
- `imag_pfail`: the mean termination-head probability along the rollout, as imagination uses it (capped at
  `failure_clip`, before the `use_fail` switch).
- `v_start`: the critic's mean value at the imagined starts.
- `width_changes`: the number of tasks whose curriculum level changed since the previous line.

They are extra outputs of the compiled policy update, from the forward pass it already makes (no second rollout).

`--keep_full_states` (DexGO only, off by default) writes the full state at every checkpoint as `state_NNNNNN.*` beside
`ckpt_NNNNNN`. It holds what `last.*` holds, about 24 MB at the preset's sizes. To replay a crash, resume from the state
before it into a new directory; its meta records `resumed_from`:

    python -m supermimic_mlx.dex.train --task dexgo --log_dir logs/dexgo/replay_009600 \
        --init_from logs/dexgo/RUN/state_009600 --init_parts all --log_every 1 ...

The replay restores the learner, the optimizers and the curriculum. It does not restore the replay buffer, the random
streams or the running episodes; a warm-up refills the buffer with the restored policy. So a replay is not the original
trajectory, and a crash may not recur at the same iteration. A kept state cannot be resumed in place, because that
would cut the run's logs back to its iteration.

Replay from 4.99 h, control vs per-start action-gradient clip 3 (ruling P3-k): policy collapses 3 (iterations 10,201-12,530) vs 0; sim_reward 0.066 vs 0.093; goals per world-minute 0.60 vs 2.26; G width 2.0 vs 0.7; tasks unlocked at ~7 h 8 vs 11. The `dexgo_macmimic` preset now carries `act_grad_clip=3.0`.

#### Phase 3 result at 24 h (2026-12-02)

Run `logs/dexgo/p3c_s0`: elliptic cone, `--act_grad_clip 3` from 4.99 h (the first 4.99 h are `p3i_s0`'s, unclipped),
one seed, mostly solo (screening evaluations every 3,000 iterations ran beside it). All 15 tasks learned by 17 h (every
width 0.5). Full evaluation of the 24-hour checkpoint (`ckpt_046383`, `--goals 16`: 46 test objects x 7 types x 16
goals, 5,152 episodes, 968 s):

| success % | TL | RL | RTL | same-type | GL | TGL | RGL | type change | RTGL |
|---|---|---|---|---|---|---|---|---|---|
| ours, default | 86.3 | 73.4 | 75.5 | **78.4** | 66.8 | 64.5 | 70.2 | **67.2** | **64.4** |
| ours, relaxed | 87.8 | 74.0 | 77.2 | 79.7 | 67.4 | 64.8 | 71.5 | 67.9 | 65.6 |
| paper, default | | | | 92.1 | | | | 67.8 | 60.5 |
| target (90 % of paper) | | | | 82.9 | | | | 61.0 | 54.5 |

Type change matches the paper (67.2 vs 67.8) and the full task beats it (64.4 vs 60.5); same-type misses its target by
4.5 points (paper 92.1). Drops end 24.8 % of episodes (TL 11.8 %, RL / RTL ~22 %, the grasp-change types 25-31 %), the
main failure. Training objects score 81.1 / 74.7 / 69.3 (a small generalization gap). The 4-goal evaluations of
36000 / 39000 / 42000 / 46383 gave same-type 76.8 / 78.8 / 74.6 / 79.5. **The targets are not met within the 24-hour
budget, so there is no headline time yet.** Next (ruling P3-l): the run continues to 30 h (beyond the budget, reported
separately); then one change at a time aimed at drops, first the grasp library regenerated under the elliptic cone
(every episode now starts ~0.26 cm / 2.5 deg off its stored grasp, settled under the pyramidal cone).

#### Wrist tracking (ruling P3-m, 2026-12-02)

**Diagnosis.** The 24 h policy (`ckpt_046383`) under the evaluator's protocol, same-type goals: 88 % of the failures
are drops, and they come from the wrist's translation step. Each control step the wrist target (the mocap body) jumps
by up to `WRIST_POS_STEP` (3 cm, the paper's value), and the stiff weld (`scene.WRIST_WELD_SOLREF` = (2 x timestep,
0.75)) pulls the wrist there in ~8 ms: 190-335 m/s^2 peaks, and the held object slips 5-37 mm per step. Halving the
translation step (untrained) cut drops from 18.3 to 7.3 % and raised success by 3.7 points on 2,208 paired same-type
episodes (46 test objects x TL / RL / RTL x 16 goals), while time-outs rose from 67 to 230.

The paper keeps 3 cm / 0.06 rad per control step, "applied to the measured wrist pose", with "PD controllers".
Controller ruling P3-m keeps the action and its scale, and changes how the wrist follows the target within the 50 ms
control period: it tracks it over the period, like a PD wrist, instead of snapping there. **This models the paper's
PD wrist. It is a deviation from our earlier near-rigid weld, not from the paper's action.**

**Change.** `--wrist_track {snap,ramp,soft}` (DexGO only; `DexGoEnv(wrist_track=)`, `DexGoTaskEnv`,
`evaluate_dexgo`). The target is the same under all three: the measured wrist pose moved by the action. Under ramp and
soft the wrist may not have reached the previous target when the next step starts. The next target is still anchored
on where the wrist is measured, which is the paper's definition, not on the previous target. So a zero action stops a
moving wrist near where it was measured.
- **snap**: today's behaviour, bit for bit. The target is set once and the stiff weld closes 45 % of the gap in the
  first physics step. Checked three ways: against HEAD's `env.py` (30 steps, both action frames, randomized, bitwise),
  by `test_snap_is_the_earlier_step_bitwise`, and end to end, where the paired same-type probe through the new code
  reproduces the diagnosis's 2,208 outcomes and step counts exactly.
- **ramp**: the batch steps one physics step at a time. Before physics step k of 6 the target is the previous target
  (the mocap's pose: the last step's target, or the reset pose) moved k/6 of the way to the new one: linear in
  position, slerp (the shorter way) in rotation. The new target itself is in force for the last physics step.
- **soft**: the target is set once, and the wrist weld gets `env.WRIST_SOFT_SOLREF` = (0.04 s, 0.6) instead of the
  scene's (`object_hold` keeps the stiff weld). The solref's nominal time constant is not the real tracking lag: the
  stiff weld (16.7 ms) already ends a step at 98 %, while 50 ms ends it at 32 % (ratio 1.0) or 74 % (ratio 0.6).
  From a grid of time constants 17-50 ms x ratios 0.5-1.0, (0.04, 0.6) is the softest that ends a full step from rest
  at ~90 % without overshooting the target's position (rotation by at most 6 %). It is a PD wrist of natural frequency 42 rad/s, about 0.8 control periods
  for its time constant.
- The run's tracking goes into `args.json` and the checkpoints' meta. `dexgo.evaluate` simulates each checkpoint
  with its run's tracking (`snap` for a run from before the option; `--wrist_track` overrides it, and the eval JSON's
  config records it). A resumed run (`--init_parts all`) keeps its checkpoint's tracking unless the flag is given, so
  `p3c_s0` resumes on snap and its physics does not change silently.

**Measured.** All numbers are untrained (the 24 h snap policy). Free hand, a full step from rest (fractions of 3 cm /
0.06 rad):

| tracking | at the step's end (pos / rot) | peak lin. / ang. acceleration | per step, constant full action | after one step + zero actions |
|---|---|---|---|---|
| snap | 0.98 / 0.96 | 197 m/s^2 / 262 rad/s^2 | 0.98 / 0.97 | 0.98 |
| ramp | 0.80 / 0.81 | 39 / 62 | 0.83 / 0.83 | 0.83 (peaks at 0.90) |
| soft (0.04, 0.6) | 0.90 / 0.93 | 53 / 71 | 0.95 / 0.98 | 0.95 (peaks at 1.00) |

Ramp's residual comes from the stiff weld trailing a moving target by ~1.25 physics steps: ~6 mm behind at a full
step's end. In steady motion the wrist moves 2.5 cm per step instead of 2.9.

Held library grasps, recorded at every physics step: 46 test objects x 4 seeded grasps (184), uniform random palm,
0.2 s settle, then 3 control steps of one action and 2 zero steps. P1: a_p a random unit vector. P3: a_p = (+-1, +-1,
+-1). PR: a_p and a_r random unit vectors.

| action | tracking | peak acc. median (m/s^2) | slip per step: mean / p90 / max (mm) | spin per step (deg) | dropped of 184 |
|---|---|---|---|---|---|
| P1 | snap | 189 | 2.02 / 5.44 / 42.9 | 2.64 | 2 |
| P1 | ramp | 32 | 0.54 / 1.18 / 7.0 | 0.53 | 0 |
| P1 | soft | 51 | 0.60 / 1.45 / 6.9 | 0.62 | 0 |
| P3 | snap | 325 | 4.85 / 12.8 / 56.4 | 7.01 | 9 |
| P3 | ramp | 55 | 0.92 / 2.42 / 10.3 | 0.97 | 0 |
| P3 | soft | 88 | 1.17 / 3.03 / 16.8 | 1.35 | 0 |
| PR | snap | 189 | 2.11 / 5.61 / 17.5 | 2.60 | 0 |
| PR | ramp | 32 | 0.64 / 1.28 / 17.5 | 0.65 | 0 |
| PR | soft | 51 | 0.69 / 1.52 / 32.6 | 0.70 | 0 |

The 24 h policy, untrained on the new tracking, under the evaluator's protocol. Paired runs, identical specs and
seeds, `--envs 276` (same-type) / 184 (grasp change). Success, drops and time-outs in % of episodes; unstable as counts.

| goals | tracking | success | drops | time-outs | unstable | steps to success (median) |
|---|---|---|---|---|---|---|
| same-type (2,208) | snap | **78.6** | 18.3 | 3.0 | 2 | 92 |
| | ramp | 58.4 | **13.7** | 27.8 | 3 | 136 |
| | soft | 55.5 | 16.0 | 28.3 | 3 | 173 |
| grasp change (736: GL, TGL, RGL, RTGL x 4 goals) | snap | **65.8** | 30.3 | 3.9 | 0 | 101 |
| | ramp | 49.2 | **20.1** | 30.3 | 3 | 142 |
| | soft | 48.5 | 23.2 | 28.1 | 1 | 196 |

Per same-type type, snap / ramp / soft:
- TL: success 86.1 / 70.4 / 66.8, drops 11.7 / 8.4 / 9.6.
- RL: success 74.0 / 53.5 / 52.2, drops 22.3 / 16.7 / 18.5.
- RTL: success 75.5 / 51.4 / 47.6, drops 20.9 / 15.9 / 20.0.

Paired against snap, ramp turns 124 of snap's 404 same-type drops into successes and 108 into time-outs, and 453 of
its 1,735 successes into time-outs.

**Why the time-outs.** Per-step records of 184 TL / RL episodes (2 goals per pair):

| | snap | soft | ramp |
|---|---|---|---|
| wrist speed at control-step ends, median | 1.5 cm/s | 9.7 cm/s | 41.3 cm/s |
| policy's \|a_p\|, median | 0.16 | 0.28 | 0.69 |
| a_p reverses between consecutive steps | 25 % | 28 % | 40 % |
| time-outs | 6 | 45 | 48 |
| time-outs that held the pose 5 steps and failed only stillness | 1 | 29 | 16 |

The snap-trained actor controls the wrist like a deadbeat controller: it expects each step's target to be reached
within the step. Its observation has no velocities, so it cannot see a wrist still moving at a step boundary. With a
lagging wrist its corrections grow and reverse, a limit cycle, most strongly under ramp. Soft's time-outs are mostly the
evaluation's stillness check (the object slower than 2 cm/s and 0.4 rad/s): a wrist correction ends a soft step still
moving.

**Simulator cost** (1,024 worlds, 6 threads, `DexGoTaskEnv` train mode with the 24 h policy + 0.1 noise, the three
interleaved in rounds of 20 steps, 120 steps each, beside a GPC training run). Median control step, physics alone /
the whole task step: snap 566 / 578 ms, ramp 514 / 523 ms, soft 507 / 516 ms. Ramp's six single-physics-step batch
calls cost nothing measurable. Each tracking runs on its own trajectory, so ramp's and soft's ~10 % lower cost
reflects their calmer contacts plus the shared machine's noise, not a cheaper step.

**P3-m's choice, superseded by P3-n below.** Ramp was the better of the two: it cut drops more in both groups (same-type
-4.6 points against soft's -2.3, grasp change -10.2 against -7.1), had the lower physics peaks (5-6x below snap, soft
3.7x) and the smaller in-hand slip, and its time-out increase was about soft's (+24.7 vs +25.3 points same-type,
+26.4 vs +24.2 grasp change). Untrained, though, **neither passed the "no offsetting time-out increase" test**:
success fell 20 points same-type and 17 points on grasp change. The rise is the snap-trained actor's limit cycle
(above). Neither the reward nor the curriculum's success test asks for stillness, so whether a trained run would learn
to settle under ramp is unmeasured.

##### Landing ramps (ruling P3-n)

Controller ruling P3-n: neither the full ramp nor soft becomes the default. A variant lands each step instead: the
target ramps from the previous target to the new one over the first k of the 6 physics steps, then holds. It is
`--wrist_track rampK` for K = 2..5 (`env.ramp_steps`); `ramp` stays k = 6. Snap and `ramp` are bit for bit as
committed in f30eb5f: checked against that commit's `env.py` (30 steps, randomized, both frames), and by
`test_ramp_is_the_committed_ramp_bitwise` and `test_snap_is_the_earlier_step_bitwise`. The policy runs below also
count, per time-out, whether the episode ever met the evaluation's default criteria without the stillness check for 5
consecutive steps: "time-outs, stillness only" is the time-outs that held the pose but never came to rest. The count
checks out: every success held the pose. Rerunning snap and ramp with the counter reproduced their earlier outcomes
exactly.

Free hand, a full step from rest:

| tracking | reached at the step's end (pos / rot) | wrist speed at the step's end | peak lin. / ang. acceleration |
|---|---|---|---|
| snap | 0.98 / 0.96 | 11 cm/s | 197 m/s^2 / 262 rad/s^2 |
| ramp (k = 6) | 0.80 / 0.81 | 59 cm/s | 39 / 62 |
| ramp2 | 0.96 / 0.97 | 15 cm/s | 98 / 161 |
| ramp3 | 0.94 / 0.98 | 20 cm/s | 66 / 110 |
| ramp4 | 0.91 / 0.96 | 26 cm/s | 49 / 86 |

Held library grasps, the same 184 grasps x 3 actions as above:

| tracking | peak acc. median, P1 / P3 (m/s^2) | slip per step, mean (mm), P1 / P3 | spin per step (deg), P1 / P3 | dropped of 552 |
|---|---|---|---|---|
| snap | 189 / 325 | 2.02 / 4.85 | 2.64 / 7.01 | 11 |
| ramp (k = 6) | 32 / 55 | 0.54 / 0.92 | 0.53 / 0.97 | 0 |
| ramp2 | 94 / 163 | 1.43 / 3.43 | 1.95 / 4.64 | 9 |
| ramp3 | 63 / 109 | 1.04 / 2.56 | 1.32 / 3.38 | 6 |
| ramp4 | 47 / 82 | 0.65 / 1.34 | 0.84 / 1.88 | 2 |

The 24 h policy, untrained on each, paired with the snap rows (the same specs, seeds and `--envs`):

| goals | tracking | success % | drops % | time-outs % | time-outs, stillness only | unstable | median steps to success |
|---|---|---|---|---|---|---|---|
| same-type (2,208) | snap | 78.6 | 18.3 | 3.0 | 19 | 2 | 92 |
| | ramp (k = 6) | 58.4 | 13.7 | 27.8 | 168 | 3 | 136 |
| | **ramp2** | **79.5** | 16.2 | 4.2 | 25 | 2 | 101 |
| | ramp3 | 77.0 | 14.9 | 8.0 | 61 | 3 | 111 |
| | ramp4 | 71.1 | 15.0 | 13.8 | 116 | 2 | 124 |
| grasp change (736) | snap | 65.8 | 30.3 | 3.9 | 4 | 0 | 101 |
| | ramp (k = 6) | 49.2 | 20.1 | 30.3 | 52 | 3 | 142 |
| | **ramp2** | **71.6** | 23.9 | 4.5 | 9 | 0 | 109 |
| | ramp3 | 67.9 | 21.1 | 10.9 | 25 | 1 | 120 |
| | ramp4 | 63.0 | 23.2 | 13.7 | 28 | 0 | 135 |

Per same-type type for ramp2 (snap in brackets):
- TL: success 88.3 (86.1), drops 8.7 (11.7).
- RL: success 75.5 (74.0), drops 18.9 (22.3).
- RTL: success 74.6 (75.5), drops 21.1 (20.9).

Paired against snap, same-type ramp2 turns 177 of snap's 404 drops into successes and 145 of its 1,735 successes into
drops. The drop cut is significant (McNemar, 200 vs 154 discordant pairs: p ~ 0.01); the +0.9 success is not. On grasp
change, ramp2 turns 92 drops into successes against 46 successes into drops (success 102 vs 59 discordant pairs:
p < 0.001).

**Decision rule (P3-n):** the best k whose untrained same-type success is within ~2 points of snap's 78.6, while it cuts
drops and peak acceleration, becomes the default.
- ramp2 (79.5, +0.9) and ramp3 (77.0, -1.6) qualify; ramp4 (71.1) does not.
- **ramp2 is the best of the two, so it is `dexgo_macmimic`'s default.** It has the higher success in both groups
  (same-type +0.9 and grasp change +5.8 points over snap, against ramp3's -1.6 / +2.1) and the smaller time-out cost
  (+1.2 / +0.6 points, against +5.0 / +7.0).
- It still cuts drops: same-type 18.3 -> 16.2 %, grasp change 30.3 -> 23.9 %.
- It halves the peak acceleration: 189 -> 94 m/s^2 for P1, 325 -> 163 for P3.
- ramp3 cuts drops and peaks further (14.9 % / 21.1 %, 63 m/s^2) at 2.5-3.7 points of success against ramp2.

`--wrist_track snap` stays selectable. `p3c_s0` and every run from before the option resume and evaluate on snap. With
ramp2 the wrist's speed at the step's end (15 cm/s on a full step) is close to snap's (11 cm/s), so the actor's
observation, which has no velocities, stays about as Markov as under snap.

**Tests.**
- `test_dexgo_env.py`, bit for bit: snap against the step before the option; ramp (k = 6) against the f30eb5f ramp.
- `test_dexgo_env.py`, the variants: `ramp_steps`; for every ramp, the target moves linearly k/n of the way and from
  physics step n on is the new target itself, bit for bit, and holds (rampK lands at physics step K); the option and
  the soft solref.
- `test_wrist_tracks_step` and `test_rotation_wrap`, parametrized over all seven trackings. A full step reaches snap
  97-98 %, ramp 80 % (residual 20 %), ramp2 96 %, ramp3 94-97 %, ramp4 91-96 %, ramp5 87-90 %, soft 90-93 %, with no
  overshoot over the next three steps. The peak acceleration falls from ~195 m/s^2 (snap) to ~97 / 64 / 48 / 39
  (ramp2-5) and ~38 (ramp). The slerp is checked at every physics step across 180 deg.
- `test_dexgo_sim.py`: the option reaches the environment.
- `test_dexgo_evaluate.py`: the evaluation takes the checkpoint's tracking, or the override.
- `test_dex_presets.py`: the option is DexGO's; the preset is ramp2; a resume keeps the checkpoint's tracking.
- `test_dexgo_train.py`: args and meta record the preset's tracking; a run started with a ramp other than the preset's
  resumes with its own.
- R2-2: the cube, Hand 1 and pen record `wrist_track: snap` (the parser's default) and are otherwise unchanged.

#### The fresh run with the final recipe (`p3f_s0`, 2026-12-02 22:28 to 12-03 22:27)

The first from-scratch run of the whole recipe: the elliptic cone, `--act_grad_clip 3`, `--wrist_track ramp2`, action
noise 0.1 (`--preset dexgo_macmimic` at 5513c62), 24 h, solo, `--keep_full_states`.

- **Learning.** All 15 tasks learned at 4.49 h (iteration 8960). The composite `p3c_s0` had them all unlocked at
  8.2 h. No collapses (sim reward under 0.03 for 20 logged rows). The training metrics are flat from ~10 h: sim
  reward ~0.16, 2.4-2.7 goals and ~1.0 drops per world-minute.
- **Screens** (`--goals 1` every 3,000 iterations): same-type 68-79 at every checkpoint but one, 027000 (13.7 h):
  82.6 / 74.6 / 69.6, drops 14.9 %. That one was a lucky draw (below).
- **`--goals 4`** (1,288 test episodes each; default success, same-type / type change / full, drops):

  | checkpoint | hours | same-type | type change | full | drops % |
  |---|---|---|---|---|---|
  | 021000 | 10.6 | 70.8 | 65.8 | 66.8 | 21.4 |
  | **027000** | 13.7 | **78.4** | **71.0** | **74.5** | 20.0 |
  | 036000 | 18.2 | 75.9 | 68.5 | 67.9 | 22.8 |
  | 047269 | 24.0 | 74.3 | 71.2 | 65.2 | 21.4 |
  | `p3c_s0` 046383 (snap, for comparison) | 24.0 | 79.5 | 68.5 | 67.9 | 23.8 |

  027000 per type: TL 84.2, RL 79.9, RTL 71.2 / GL 75.0, TGL 67.9, RGL 70.1 / RTGL 74.5; training objects 79.9 /
  78.1 / 72.8 with 15.2 % drops.
- **Verdict.** Type change and full meet their targets (61.0 / 54.5) and beat the paper (67.8 / 60.5). Same-type
  misses: 78.4 against 82.9, ~4 standard errors short, so the 16-goal evaluation was not run (ruling P3-o). Trained
  under ramp2, drops fell from ~24 % to 20-21 % and same-type did not move. Drops are still ~80 % of the failures;
  time-outs ~1-6 %.

##### Is the translation step still the cause? (paired probe on 027000)

The drop diagnosis's counterfactual, rerun on the ramp2-trained policy: the same 2,208 same-type episodes (16 goals,
ramp2), as trained and with the policy's translation output halved (the wrist moves at most 1.5 cm per control step).

| condition | success % | drops % | time-outs % | time-outs, stillness only | median steps to success |
|---|---|---|---|---|---|
| as trained | 77.3 | 16.1 | 6.6 | 91 | 87 |
| translation x 0.5 | 76.4 | **8.1** | 15.6 | 150 | 136 |
| (snap policy, as trained / x 0.5) | 78.6 / 82.2 | 18.3 / 7.3 | | | |

Per type, drops TL 10.7 -> 5.4, RL 17.3 -> 8.2, RTL 20.2 -> 10.6. Halving the step turns 186 drops into successes
and 74 successes into drops; the policy, trained for 3 cm steps, pays the rest back in time-outs. **Drops halve on
both policies**, so the step's speed causes them, and training under ramp2 learned to avoid only part of it.

A second failure mode for later: ~4 % of same-type episodes time out holding the goal pose without coming to rest
(the evaluation's object speed under 2 cm/s). The reward and the curriculum's success test do not ask for stillness.

**Ruling P3-p: the next run halves the translation step to 0.015 m** (`--wrist_pos_step`, the DexGO preset's;
rotation 0.06 rad and everything else unchanged), a deviation from the paper's 3 cm. A fresh 24 h run, solo,
screened every 3,000 iterations with `--goals 4` on the test objects (`--train_goals 0`): a standard error of ~1.2
points against `--goals 1`'s ~2.3, whose best-of-13 draw misled at 027000.

`--wrist_pos_step` (668f757): metres per control step at |a_p| = 1, 0.03 (the paper's) by default everywhere, 0.015
in `dexgo_macmimic`. The simulator and the world model's executed action (`DexGoTask.executed`, imagination) read
the same value. A resume keeps its checkpoint's step (0.03 for runs from before the option), and the evaluation uses
the checkpoint's unless overridden and records it. The grasp-library tool stays at 0.03. With the default, stepping
is bit for bit as before (tested in both action frames, snap and ramp2).

#### The halved translation step (`p3h_s0`, 2026-12-06 23:56 to 12-07 08:34): refuted

**Run.** `dexgo_macmimic` at 66fb134 (ramp2, elliptic, clip 3, noise 0.1, translation step 0.015 m), solo apart
from the user's own workloads from ~00:00 (load ~30-45; hours are inflated against a solo run). It stopped at
iteration 8,000 because the launch command left out `--iterations 100000` (the default is 8,000). It was resumed in
place from its full state (ruling P3-r: learner, optimizers, curriculum, iteration count and training clock; the
replay refilled on the clock). DexGO's schedules do not depend on `--iterations`, so the procedure is unchanged.
Lesson: copy a run's command from its `args.json`.

**Equal-iteration comparison** (`--goals 4`, test objects; `p3f_s0`'s earlier checkpoints re-evaluated with goals 4
for this, their goals-1 copies kept as `*_g1`):

  | iteration | `p3h_s0` same / change / full, drops | `p3f_s0` same / change / full, drops |
  |---|---|---|
  | 3,000 | 13.6 / 13.4 / 9.8, 40.7 | |
  | 6,000 | 39.3 / 37.9 / 34.2, 25.4 | |
  | 9,000 | 48.4 / 47.6 / 42.4, 22.0 | 62.7 / 58.5 / 53.8, 28.8 |
  | 12,000 | 49.1 / 49.5 / 44.6, 21.7 | 63.8 / 60.0 / 57.1, 26.5 |
  | 15,000 | 58.5 / 58.3 / 58.2, 22.5 | 72.1 / 61.8 / 62.0, 24.5 |

**Ruling P3-s** (set before the 12,000 screen): stop if it trails `p3f_s0` by more than 5 points same-type at both
12,000 and 15,000. It trailed by 14.7 and 13.6 and was stopped at 15,000 (8.5 h). The halved step cuts drops a few
points, but time-outs nearly triple (~30 % against ~11 % per type at 9,000) and learning is slower. The trained
policy did not re-learn the timing as P3-p bet. The option stays; the preset goes back to 0.03 with the next recipe.

**Where the time-outs were** (paired probes on both 9,000 checkpoints, same-type, goals 4, each at its own step).
The halved step had 121 time-outs that never reached the pose, against 42. They are not the speed limit: in the last
200 steps the translation output was small (|a_p| 0.14, saturated 3 % of steps) and the wrist moved 0.7 cm net. They
stall far off, a median 3.3 cm and 62 deg away (`p3f_s0`'s are near misses, 0.6 cm and 15 deg). RL accounts for most:
the rotation error grows from 58 deg at the start to 113 deg a quarter in, and ends at 106 deg (`p3f_s0`: 24 / 23).

**The previous run plateaus.** `p3f_s0`'s goals-4 curve is 62.7 (9k), 63.8 (12k), 72.1 (15k), 70.8 (21k), 78.4 (27k),
75.9 (36k), 74.3 (47k, 24 h) same-type, with every kernel width at 0.5 from ~27k. More hours do not reach 82.9.
Drops (~20 %) are the ceiling.

#### What the drops are (diagnosis on `p3f_s0` 027000, 2026-12-07)

- **Where.** Same-type drops by start family: pinch 16.6 %, envelop_side 20.9 %, envelop_wrap 9.0 % (wrap to wrap
  5.7 %). By length: under 15 cm 26.8 %, over 25 cm 9.0 %. Heavier objects (> 0.25 kg) 20.1 % against 13-14 %.
  Friction makes no difference. The worst objects are all 10-16 cm (33-40 %).
- **Does the learner see them coming?** One step ahead, both the termination head and the world model are calibrated
  on real episodes: mean head p_fail 0.00081 per step against a real drop rate of 0.00076. 32-step imagined rollouts
  from real states along the real actions and pulses agree in aggregate (P(drop within 32) imagined 0.025, real
  0.023, AUC 0.98), but foresight is short:

  | real drop in (steps) | 1-4 | 5-8 | 9-16 | 17-24 | 25-32 | 33-64 |
  |---|---|---|---|---|---|---|
  | imagined P(termination within 32) | 0.98 | 0.75 | 0.56 | 0.42 | 0.36 | 0.10-0.18 |

  The slip that ends in a drop starts a median 54 steps (2.7 s) before it, longer than the 32-step horizon. The world
  model's one-step slip is about 1.2x under the real one across the range (partly the norm of a noisy quantity, not a
  blind spot). The head adds almost nothing over the drop rule on the predicted state.
- **Untrained counterfactuals** (552 same-type episodes, goals 4):

  | change | success % | drops % | time-outs % |
  |---|---|---|---|
  | as trained | 77.5 | 15.9 | 6.5 |
  | translation command may change at most 0.5 / 0.25 per step | 69.0 / 56.7 | 14.0 / 13.2 | 17.0 / 30.1 |
  | whole wrist command at most 0.5 per step | 68.5 | 12.9 | 18.7 |
  | translation dead zone 0.03 / 0.05 / 0.10 (top speed kept) | 76.6 / 78.1 / 77.7 | 16.1 / 14.7 / 15.4 | 7.3 / 7.3 / 6.9 |
  | finger PD stiffness x 1.5 (physics only) | 60.0 | 25.5 | 14.5 |

  Every slowing lever buys a few drop points with many more time-outs. The dead zone does not touch the
  stillness-only time-outs, so they are not small wrist commands. Stiffer fingers confuse a policy tuned to its own
  finger dynamics, so that probe cannot say whether grip matters.
- **Grip.** The policy loosens its grip after the start: summed squared finger torque 3.0 in the first quarter, 1.9
  in the middle (drops and successes alike; the 2 N m limit is reached in under 5 % of steps). The torque penalty is
  -0.02 to -0.03 per step against ~0.35 of goal kernel.

**Ruling P3-t: the next run lowers the torque penalty's weight from 0.01 to 0.0025** (`--torque_weight`, 531112b; the
paper's 0.01 stays the default) on the paper's 3 cm step, otherwise `p3f_s0`'s recipe. Drops cap the policy and are
slip-driven. Imagination cannot plan against most of them, so the policy needs a margin, and this lever costs no
speed. MuJoCo's softer contacts plausibly need a firmer grip than the paper's simulator for the same hold. A recorded
deviation from the paper's reward. `p3t_s0` started 2026-12-07 08:34 at 531112b (its args diffed against `p3f_s0`'s:
only the log directory, `--wrist_pos_step 0.03` and `--torque_weight 0.0025` differ). It is screened like `p3h_s0`
and stopped by the same equal-iteration rule.

#### The lower torque weight (`p3t_s0`, 2026-12-07 08:34 to 13:49): refuted

Goals-4 screens (same-type / type change / full, drops %), against `p3f_s0` at equal iterations:

| it | `p3t_s0` | `p3f_s0` | `p3h_s0` (halved step) |
|---|---|---|---|
| 3,000 (1.50 h) | 10.0 / 17.2 / 8.2, 39.4 | not screened | 13.6 / 13.4 / 9.8, 40.7 |
| 6,000 (3.04 h) | 37.1 / 38.4 / 32.6, 31.0 | not screened | 39.3 / 37.9 / 34.2, 25.4 |
| 9,000 (4.70 h; `p3f` 4.51 h) | 45.5 / 46.6 / 44.0, 27.3 | 62.7 / 58.5 / 53.8, 28.8 | 48.4 / 47.6 / 42.4, 22.0 |

Stopped at it 9,950 (ruling P3-u), before the equal-iteration rule's 12k / 15k checks: 17 points behind at 9k, and a
probe of the 9k checkpoint (same-type, goals 4, every step recorded) shows why:

| 9k checkpoint | success | drops | time-outs | stillness-only time-outs | finger \|tau\|^2, drop episodes (first quarter / middle / last 20 steps) |
|---|---|---|---|---|---|
| `p3t_s0` (0.0025) | 46.4 | 26.8 | 26.8 | 108 of 552 | 3.79 / 3.84 / 3.18 |
| `p3f_s0` (0.01) | 61.4 | 25.9 | 12.7 | 28 of 552 | 3.04 / 1.92 / 1.57 |

The lower weight did what it was meant to (twice the mid-episode finger torque), and drops did not move. The extra
time-outs are episodes that reach the goal but never hold still for the evaluator: training's success has no
stillness check, and the torque penalty was what kept the fingers calm. In both runs the drop episodes lose finger
contacts on the way down (fingers in contact 2.9 -> 2.5 -> 1.9; contact force 52 -> 42 -> 27 N). Grip torque is not
what drops depend on.

Two more probes on `p3f_s0` 027000 rule out the other cheap explanations:

- **The critic already sees drops coming.** Its value on the real states of 552 recorded same-type episodes falls
  before a drop: AUC (lower value = drop episode, against never-drop episodes) 0.96 at 1-8 steps before, 0.78 at 17-32,
  0.70 at 49-64, 0.63 at 97-128, 0.50 beyond (position-matched: 0.76 / 0.65 / 0.59). That is as good as a classifier
  trained directly on the same data (0.73 at 1-16 steps). A critic fit on real returns would add little.
- **Harder friction does not hold better.** The same checkpoint under impratio 30: 62.9 % / drops 34.6 %; impratio 100:
  18.7 % / 75.7 % (10: 77.5 / 15.9). Not a lever.

In imagination the drop term is about 1 % of the objective (its 26-27k: kernel +11.6, cover +0.8, torque and
smoothness -1.2, drop -0.5, the critic's bootstrap +43.6). The policy is warned and pays little for ignoring it.

**Ruling P3-u: P3-t refuted (the torque weight stays 0.01, the paper's); the next lever is the drop penalty, -30 ->
-90** (`--drop_penalty`, a recorded deviation from the paper). It is screened as a fine-tune of `p3f_s0` from its
27,000 full state (`--init_parts all`) for about 6,000 iterations against `p3f_s0`'s own continuation (goals-4
same-type 78.4 at 27k, 75.9 at 36k, 74.3 at 47k). Only a lever that lifts that plateau earns a fresh 24 h run.

#### The drop penalty -90 (`p3u_ft27`, 2026-12-07 14:08 to 16:45): refuted

**Run.** A fine-tune of `p3f_s0` from its 27,000 full state (`--init_from .../state_027000 --init_parts all`: learner,
optimizers, curriculum, iteration count and training clock; the replay refills), `--drop_penalty -90` in the simulator
and in imagination, everything else as `p3f_s0` (ramp2, translation step 0.03 m, torque weight 0.01). Its first 20
minutes shared the GPU with the codec's Stage 2 (0.17-0.19 it/s); that run was paused and it ran solo afterwards
(0.3-0.5 it/s).

| | same-type | type change | full | drops % |
|---|---|---|---|---|
| `p3u_ft27` 030000 (`--goals 4`) | 75.7 | 70.8 | 67.4 | 21.4 |
| `p3f_s0` 027000 / 036000 | 78.4 / 75.9 | 71.0 / 68.5 | 74.5 / 67.9 | 20.0 / 22.8 |

Training log (goals and drops per world-minute, then drops per goal):

| iterations | `p3u_ft27` | `p3f_s0` |
|---|---|---|
| 28,000-29,000 | 2.52 / 0.84 (0.333) | 2.50 / 1.06 (0.423) |
| 29,000-30,150 | 2.30 / 0.91 (0.395) | 2.74 / 1.08 (0.392) |

**Ruling P3-v** (stopped at iteration ~30,220 instead of the planned 33,000): both success criteria fail at the first
screen (drops not lower, same-type under 78). The training log settles it: drops per goal attempt are where
`p3f_s0`'s are. Tripling the penalty changed neither how cautious the policy is nor how often it drops. The drop
penalty stays -30, the paper's.

**Next: the halved translation step as a fine-tune** (`p3v_ft27`: `--wrist_pos_step 0.015` from the same 27,000
state, everything else as `p3f_s0`). Untrained on 027000, halving the translation output halved drops (16.1 % to
8.1 % of 2,208 same-type episodes) and lost it again in time-outs (6.6 % to 15.6 %). From scratch (`p3h_s0`) the slow
step slowed learning. A fine-tune starts from a competent policy, and the world model's executed action reads the
step, so imagination sees the slower wrist at once. Success: drops clearly under ~15 % and same-type above ~80 at
30,000 or 33,000. If it works, the recipe for the fresh 24 h run is the step schedule (0.03 m, then 0.015 m).

#### The halved translation step as a fine-tune (`p3v_ft27`, 2026-12-07 16:47 to 18:55): refuted

**Run.** `p3f_s0`'s 27,000 full state with `--wrist_pos_step 0.015`, everything else as `p3f_s0`, solo.

| | same-type | type change | full | drops % | same-type drops / time-outs (of 552) |
|---|---|---|---|---|---|
| `p3v_ft27` 030000 (`--goals 4`) | 74.6 | 71.0 | 74.5 | 18.6 | 91 / 49 |
| `p3f_s0` 027000 | 78.4 | 71.0 | 74.5 | 20.0 | 93 / 26 |

The training log was misleading here. Goals per world-minute rose 2.5x (drops per goal 0.13 against 0.39) from the
first logged rows, before any learning. Training adds action noise of 0.1 times the step, so a halved step halves the
wrist's jitter (3 mm to 1.5 mm per step) against a success test of about 5 mm held for 5 steps. The evaluation has no
noise.

**Why the drops came back** (per-step probe of 030000 against `p3f_s0` 027000, same-type, goals 4):

| | wrist travel before a drop, 9-32 / 33-64 steps (mm per step, median) | translation output \|a_p\| | saturated |
|---|---|---|---|
| `p3f_s0` 027000 (step 0.03) | 14.3 / 15.3 | 0.46 / 0.47 | 10 / 12 % |
| `p3v_ft27` 030000 (step 0.015) | 15.4 / 14.3 | 0.71 / 0.65 | 40 / 36 % |

Within 3,000 iterations the policy doubled its translation output and got back to the same physical speed while
relocating, about 15 mm per step, and with it the same drops. Halving the step untrained halved the drops only
because the old policy then moved at half speed. **Ruling P3-w:** stopped at 30,000 because drops were back at
`p3f_s0`'s.

#### What the drops are not (diagnosis on `p3f_s0` 027000, 2026-12-07)

- **Not unseen by imagination.** From 27,290 recorded real states (every 4th step of 552 same-type episodes), the actor
  runs closed-loop in imagination for 32 steps at three translation steps:

  | step (m) | imagined P(drop within 32) | ratio to 0.03 |
  |---|---|---|
  | 0.015 | 0.0201 | 0.78 |
  | 0.03 | 0.0257 (real: 0.0233) | 1 |
  | 0.045 | 0.0545 | 2.12 |

  The imagined probability ranks the real drops within 32 steps with AUC 0.91. Imagination does tie drops to the
  wrist's speed, strongly when faster, but credits slowing down with about half its real benefit (0.78 against ~0.5
  in the simulator).
- **Not in-hand slip.** By finite differences, the object moves a median 1.9 mm and 2.2 deg per step in the hand in
  episodes that never drop: T and R move it in the hand by design. Slip rises only in the last ~8 steps before a drop
  (AUC 0.91), 0.70 at 9-16 steps ahead, and an episode's total slip over its first 32 steps does not predict its drop
  (AUC 0.48). A slip penalty would fight the task.
- **Not my drop rule.** All 83 drops are the distance rule: at the last state before the drop the object is a median
  12.2 cm from the segment and leaving at ~3 cm per step. The no-contact rule never fired, and no never-drop episode
  had 5 steps without contact. The drops are real losses. The paper's same-type is 92.1-94.7 %, so its drops must be
  far below our ~17 %.
- **What does precede them:** the wrist is relocating. It travels a median 12-15 mm per step in the 64 steps before a
  drop, against 3.7 mm over all steps of never-drop episodes.

**Ruling P3-x: next, a quarter translation step as a fine-tune** (`p3x_ft27`, `--wrist_pos_step 0.0075`, from the same
27,000 state). The speed the policy wants while relocating becomes unreachable: at most 7.5 mm per axis and step, 13 mm
in norm. Untrained, ~7 mm per step halved the drops, and a 60 cm relocation still fits in 60-80 of an evaluation's
1,200 steps. Success: same-type drops at or under ~10 % and same-type above ~80. The risk is time-outs: `p3v_ft27`
kept 45-49.

#### The quarter translation step as a fine-tune (`p3x_ft27`, 2026-12-07 19:15 to 12-08 00:06): best so far, same-type 1.7 short

**Run.** `p3f_s0`'s 27,000 full state with `--wrist_pos_step 0.0075`, everything else as `p3f_s0`, solo apart from its
screener. The training clock counts 13.684 h at 0.03 m up to 27,000 and then the fine-tune. The full evaluations ran
on 2026-12-30 beside the codec's Stage 2; that affects their wall time, not their results.

| | clock (h) | same-type | type change | full | drops % | same-type drops / time-outs |
|---|---|---|---|---|---|---|
| `p3x_ft27` 030000, `--goals 4` | 16.52 | 82.2 | 77.9 | 72.3 | 11.9 | 49 / 49 of 552 |
| `p3x_ft27` 033000, `--goals 4` | 18.46 | 79.9 | 73.2 | 73.9 | 13.2 | 53 / 58 of 552 |
| **`p3x_ft27` 030000, `--goals 16`** | 16.52 | **81.2** | **77.2** | **74.6** | 12.0 | 198 / 217 of 2,208 |
| `p3x_ft27` 033000, `--goals 16` | 18.46 | 80.1 | 74.9 | 73.4 | 12.5 | 203 / 236 of 2,208 |
| `p3f_s0` 027000, `--goals 4` | 13.68 | 78.4 | 71.0 | 74.5 | 20.0 | 93 / 26 of 552 |
| `p3c_s0` 046383, `--goals 16` (24 h) | 24.00 | 78.4 | 67.2 | 64.4 | 24.8 | |
| target (90 % of the paper's) | | 82.9 | 61.0 | 54.5 | | |
| paper | | 92.1 | 67.8 | 60.5 | | |

- **Targets.** At 030000, type change and full pass and beat the paper (77.2 vs 67.8, 74.6 vs 60.5). Same-type misses
  by 1.7 points (81.2 vs 82.9). At 2,208 episodes the standard error is ~0.8, so the miss is ~2 standard errors.
  Closing it takes 38 more successes. Relaxed same-type is 83.2, but the target is on default success.
- **Drops.** Against `p3c_s0`'s 24 h checkpoint, drops halve (24.8 to 12.0 %), and same-type drops are 9.0 %. P3-x's
  criteria (same-type drops at or under ~10 %, same-type above ~80) are met.
- **Time-outs.** They are now the larger half of the same-type failures: 217 time-outs against 198 drops. Only 34 of the
  217 ever met relaxed success on the way, so most are not near-misses on the stillness check. The episode records keep
  only flags and step counts, not the final error, so what the other 183 look like is unknown.
- **33,000 is no better.** Same-type 80.1 vs 81.2, about 1.3 standard errors and within noise, with more time-outs
  (236 vs 217). Training past 30,000 did not close the gap.
- **Train split** at 030000 (`--train_goals 4`, 123 objects): 77.8 / 78.0 / 75.8, drops 10.3 %.

The headline is not met: no checkpoint passes all three targets on the full evaluation. If one does later, the recipe
to report is "0.03 m until 27,000, then 0.0075 m". It was chosen after `p3f_s0` had plateaued, which the record has to
say.

**Next (not started; the user asked for a break after this part).** First, a diagnosis on 030000's same-type
time-outs: the final position and rotation error, contacts, and object speed at step 1,200, and whether the wrist is
still moving or has stalled. Then one variable, picked from what that shows:
- stalled far from the goal: the step cap is too low for some relocations;
- close but not still: the stillness or contact checks.

The cheapest ways to win the 38 episodes are the time-outs, since 183 never got within the relaxed bar. Drops are
already where P3-x aimed.

#### MuJoCo's physics step at evaluation (ruling P3-y, 2026-12-30)

**Where the idea came from.** The physics-engine A/B on the Linux machine (its `docs/engine_ab.md`, branch
`linux-cuda`) used the Hand 2 cube task with that machine's own MuJoCo-trained policies, three seeds:
- SuperDex (100 iterations) and Newton's Kamino solver dropped the cube 4-10x less often than MuJoCo. SuperDex costs
  ~80x MuJoCo's CPU time per world-step.
- On MuJoCo itself, under randomization, splitting the 10 ms physics step in 4 roughly halved the drops. Adding the
  elliptic cone, impratio 10 and condim 4 cut them a little more.
- The elliptic cone with impratio 10 alone changed little.

DexGO already has the elliptic cone, impratio 10 and condim 4, but steps physics at 8.33 ms (1/120 s, 6 per control
step).

**Test.** The new evaluation option `--substeps N` (c2b802e) splits each physics step in N. The timestep becomes
1/(120 N) s with 6 N steps per control step, and ramp2 ramps over the first 2 N of them. The ramp, the control step
and every solref keep their lengths in seconds. The test ran `p3x_ft27` 030000 on all 5,152 test episodes at N = 4
(2.08 ms). Training is untouched: the policy trained at 8.33 ms. An episode's outcome depends on its spec alone, so
the two evaluations pair per episode.

| 030000, `--goals 16` | same-type | type change | full | drops % | same-type drops / time-outs |
|---|---|---|---|---|---|
| physics 8.33 ms (as trained) | 81.2 | 77.2 | 74.6 | 12.0 | 198 / 217 of 2,208 |
| **physics 2.08 ms (`--substeps 4`)** | **85.3** | **80.3** | **81.2** | 8.4 | 114 / 211 of 2,208 |
| target | 82.9 | 61.0 | 54.5 | | |

- **Paired comparison.** Same-type gains 251 episodes and loses 161, net +4.1 points (McNemar z 4.4). Type change: +3.1
  (z 3.4). Full: +6.6 (z 4.3). Over all 5,152 episodes: +4.1 (z 6.7).
- **Where the gain comes from.** Drops fall: 619 to 432 overall, and 198 to 114 same-type, of which 114 drops became
  successes. Time-outs barely move (217 to 211), and steps to success fall (TL 164 to 140).
- **Targets.** All three are met at 2.08 ms. TL is 89.8 against the paper's same-type 92.1.

**Ruling P3-z: not the headline yet.** The pre-registered evaluation (plan Call 8) uses the scene's 1/120 s physics.
Choosing a finer step after seeing it help is a change of evaluation conditions. It is defensible only if the finer
step is where MuJoCo's answer has converged: in that case 8.33 ms under-resolves the grasp contacts, and a converged
step is the more faithful simulation. Checks queued (evaluation only):
1. 030000 at N = 8 (1.04 ms). If it matches N = 4 within noise, the physics has converged.
2. `p3f_s0` 027000 (the fresh run, before the fine-tune) at N = 1 and N = 4, both `--goals 16`. Does the gain carry to
   a policy trained at the paper's 3 cm step, and would a single fresh run meet the targets without the mid-run step
   change?

If both hold, the record reports both evaluations side by side: as pre-registered at 8.33 ms, and at converged physics
as a recorded deviation. The clean follow-up is training at the converged step, so training and evaluation physics
match. It costs ~4x the simulator's share of training time, which is unmeasured.

**Pre-registered before the N = 8 result (2026-12-30 ~10:05).** The split count is chosen by convergence, never by
score. N = 4 counts as converged if N = 8 agrees with it on every group (same-type, type change, full) within 2 paired
standard errors, about 1.5 points on same-type. In that case N = 4 is the step reported, whether N = 8 scores higher
or lower. If they disagree, N = 16 is evaluated, and the smallest N that agrees with 2N is reported.

Either way the record carries both lines: the pre-registered protocol at 8.33 ms (81.2 / 77.2 / 74.6) and the
converged step. Convergence shows only that the finer step resolves MuJoCo's contact model better, not that it is
closer to hardware. The target itself comes from the paper's simulator (Isaac Lab, MANO hand), not from either of our
steps, and there is no released policy to run at both. The Linux machine's review gave the same caveats.

**Result of the checks (2026-12-30 11:17).** All three evaluations use `--goals 16` on the test objects, paired per
episode; "2 SE" is twice the paired standard error of the difference.

| 030000 (`p3x_ft27`) | same-type | type change | full | drops % | time-outs |
|---|---|---|---|---|---|
| N = 1 (8.33 ms) | 81.2 | 77.2 | 74.6 | 12.0 | 487 |
| N = 4 (2.08 ms) | 85.3 | 80.3 | 81.2 | 8.4 | 467 |
| N = 8 (1.04 ms) | 85.0 | 80.2 | 78.3 | 8.5 | 492 |
| N = 8 minus N = 4 | -0.3 (2 SE 1.5) | -0.1 (2 SE 1.5) | **-3.0 (2 SE 2.8)** | | |

- **Convergence: N = 4 fails the pre-registered rule, narrowly.** Same-type and type change agree to 0.3 points.
  Full (RTGL, only 736 episodes) falls 3.0 points: 42 episodes gained, 64 lost, z -2.1, against a 2.8-point bar.
  With three groups each tested at 2 SE, a false alarm somewhere has odds of roughly 1 in 8 even if the physics has
  converged. But the rule was written in advance, so it binds: **N = 16 (0.52 ms) on 030000 is running**, and the
  smallest N that agrees with 2N is the one reported.
- **The targets are met at both N = 4 and N = 8**, by wide margins on type change and full (80.2 and 78.3 against 61.0
  and 54.5). Same-type has the thinnest margin: 85.0 against 82.9.
- **Drops stop falling after N = 4** (432 to 438). Whatever the finer step fixes, N = 4 already captures most of it;
  the full-group loss at N = 8 is 16 more time-outs (56 to 72) and 6 more drops.

| `p3f_s0` 027000 (fresh run, 3 cm step, 13.7 h) | same-type | type change | full | drops % | time-outs |
|---|---|---|---|---|---|
| N = 1 (8.33 ms) | 77.4 | 72.6 | 72.6 | 19.3 | 312 |
| N = 4 (2.08 ms) | 83.3 | 74.9 | 73.2 | 12.9 | 457 |
| N = 4 minus N = 1 | **+5.9 (z 6.3)** | +2.3 (z 2.3) | +0.7 (z 0.4) | | |

- **The gain carries to the policy trained at the paper's 3 cm step.** Same-type gains 5.9 points, the largest
  shift of any group. At N = 4 the fresh run meets all three targets, but same-type only by 0.4 points, inside its
  own noise.
- **A third of the removed drops become time-outs, not successes**: drops 994 to 663, time-outs 312 to 457. The
  fine-tune still matters at N = 4: 030000 beats 027000 by +2.0 same-type (z 2.1), +5.3 type change (z 5.1) and +8.0
  full (z 4.4).

**What this means for the headline.** The pre-registered protocol (N = 1) still has no checkpoint that meets all
three targets: best 81.2 same-type, 1.7 short. At any split of 4 or more, 030000 (16.5 h) meets them all. If N = 16
confirms convergence, the headline candidate is "030000 at the converged step, 16.5 h", reported as a deviation next
to the N = 1 line. It is a candidate, not a result, until the earlier `p3x_ft27` checkpoints are checked at the same
step: the headline is the first checkpoint that meets the targets.

**N = 16 settles it (2026-12-30 12:35): N = 8 is the converged step.**

| 030000 (`p3x_ft27`) | same-type | type change | full | drops % | time-outs |
|---|---|---|---|---|---|
| N = 8 (1.04 ms) | 85.0 | 80.2 | 78.3 | 8.5 | 492 |
| N = 16 (0.52 ms) | 84.8 | 80.6 | 80.0 | 7.8 | 509 |
| N = 16 minus N = 8 | -0.2 (2 SE 1.4) | +0.4 (2 SE 1.5) | +1.8 (2 SE 2.8) | | |
| N = 16 minus N = 4 | -0.5 (2 SE 1.5) | +0.3 (2 SE 1.6) | -1.2 (2 SE 2.7) | | |

- **By the pre-registered rule, N = 8 is reported.** N = 8 agrees with N = 16 on every group. N = 4 disagreed with
  N = 8 on full, and the rule takes the smallest N that agrees with 2N, so N = 4 is out even though it also agrees with
  N = 16. The full group's N = 8 dip (78.3, between 81.2 and 80.0) was most likely noise, but the rule was fixed in
  advance and stands.
- **The converged step is 1/960 s (1.04 ms), 48 physics steps per control step.** At N = 8, 030000 meets all three
  targets: 85.0 / 80.2 / 78.3 against 82.9 / 61.0 / 54.5. Drops are 8.5 % of episodes, against 12.0 % at 8.33 ms.
- **Headline search (running).** The headline is the first checkpoint on the evaluated 3,000-iteration grid that meets
  all three targets at N = 8 on `--goals 16`. `p3x_ft27` branches from `p3f_s0` 027000, so the plain run comes first:
  027000 at N = 8 (it met at N = 4 by 0.4 points on same-type), then 024000, 021000 and so on, stopping at the first
  miss. If 027000 misses, the headline is 030000 at 16.5 h.

**027000 meets at N = 8 (2026-12-30 14:06): the headline is now at most 13.7 h.**

| 027000 (`p3f_s0`, 13.684 h) | same-type | type change | full | drops % | time-outs |
|---|---|---|---|---|---|
| N = 4 | 83.3 | 74.9 | 73.2 | 12.9 | 457 |
| N = 8 | 83.2 | 73.1 | 71.2 | 13.5 | 484 |
| N = 8 minus N = 4 | -0.1 (2 SE 1.5) | -1.9 (2 SE 1.8, z -2.1) | -2.0 (2 SE 2.9) | | |

- **Same-type clears 82.9 by 0.3 points**, against a standard error of about 0.8 points on 2,208 episodes. The targets
  are point estimates throughout this record, so 027000 counts as meeting them, but the margin is thin and is reported
  with it.
- **The plain 3 cm run reaches the targets on its own**, without the 7.5 mm fine-tune. The fine-tune's value is the
  extra margin at 030000 (+1.8 / +7.1 / +7.1 at N = 8), not the crossing itself.
- **Next:** 024000 at N = 8 (running), then 021000 and back, stopping at the first miss.
