# Results on a MacBook Pro M4 Pro

Machine: MacBook Pro (Mac16,8), M4 Pro, 14 CPU cores (10 P + 4 E), 48 GB, macOS 26.5, automatic power mode. 4096
training worlds, 40 evaluation clips. The machine was shared with other workloads during these runs, so wall-clock
times carry a few percent of noise; iterations are exact.

## Time to target

Target: normalized evaluation return >= 0.82 with 0 of 40 clips failed. "First clean" is the first such checkpoint;
"strict" additionally asks for three consecutive checkpoints (100 iterations apart) and reports the first of them.

| Preset | Runs | Speed | First clean | Strict |
|---|---|---|---|---|
| `blinkmimic` | 1 | 0.61 it/s | 38.2 min (it 1400) | 44.0 min (it 1600) |
| `xmimic` | 1 | 0.65 it/s | 54.2 min (it 2100) | not reached in 57 min |
| `macmimic_v1` | 3 seeds | 0.94-0.97 it/s | 29.1 min (mean) | 29.2 / 30.1 / 27.9 min (it 1700 / 1700 / 1600), mean 29.05 |
| `macmimic` | 3 seeds | 1.09-1.11 it/s | 21.6 min (mean) | 21.3 / 21.0 / 22.5 min (it 1400 / 1400 / 1500), mean 21.62 |

`macmimic` reaches the strict target 2.04x faster than `blinkmimic` (44.0 / 21.6 min) and at least 2.6x faster than
`xmimic`; its first version, `macmimic_v1`, does it 1.52x / at least 1.95x faster. The baselines are single runs;
between seeds the strict iteration varies by about +-100 iterations (seed 2 of `macmimic`: 22.5 min, 1.95x on its own).
The `macmimic` runs (2026-11-18) were timed with the machine mostly idle (other processes under ~20% of one core at
their start).

`macmimic` differs from `macmimic_v1` in five settings (`--wm_lr_mult 8 --wm_batches 3 --ln_bf16 --lr_decay_by 800`,
and from iteration 400 a policy batch of 1280 with `--focus_replay 0.1`);
[docs/macmimic_hillclimb.md](docs/macmimic_hillclimb.md) has the reasoning and every variant tried.

The threshold flatters a run that has just crossed it. At equal tracking quality (the `blinkmimic` checkpoint at its
strict point: return 0.847, body position error 3.9 cm) `macmimic_v1` needs about 34-35 min, a gain of about 1.25x;
`macmimic` reaches 0.833 / 4.1 cm by 27.7 min (it 1800) and has not been run longer, so its equal-quality gain is
not measured.

## Tracking quality

`tools/eval_metrics.py`, upstream's protocol.

| Checkpoint | Train time | Return | Failed clips | Body position | Body orientation | Joints | Foot slip | Contact accuracy |
|---|---|---|---|---|---|---|---|---|
| `blinkmimic`, it 1600 | 44 min | 0.847 | 0 | 3.94 cm | 7.90 deg | 3.97 deg | 7.05 cm/s | 0.750 |
| `blinkmimic`, it 3500 | 101 min | 0.841 | 1 | 3.27 cm | 6.79 deg | 4.12 deg | 6.67 cm/s | 0.763 |
| `macmimic_v1` seed 0, it 1700 | 29 min | 0.834 | 0 | 4.09 cm | 8.04 deg | 4.19 deg | 7.29 cm/s | 0.743 |
| `macmimic_v1` seed 0, it 2000 | 34 min | 0.840 | 0 | 3.93 cm | 7.79 deg | 4.21 deg | 7.33 cm/s | 0.746 |
| `macmimic` seed 0, it 1400 | 21 min | 0.822 | 0 | 4.42 cm | 8.83 deg | 4.42 deg | 7.47 cm/s | 0.739 |
| `macmimic` seed 0, it 1800 | 28 min | 0.833 | 0 | 4.13 cm | 8.22 deg | 4.37 deg | 7.20 cm/s | 0.745 |
| BlinkMimic upstream (published), it 3500 | - | 0.862 | - | 3.44 cm | 7.02 deg | 4.19 deg | 6.66 cm/s | 0.765 |

The `blinkmimic` port at iteration 3500 matches upstream's published tracking errors; its return is 0.860 at
iteration 3400 and 0.841 at 3500, where one clip fails.

## Reproduce

```bash
bash scripts/train.sh macmimic logs/macmimic_s0 --seed 0
uv run python -m supermimic_mlx.evaluate --run_dir logs/macmimic_s0 --min_it 1000
uv run python tools/time_to_target.py logs/macmimic_s0
uv run python tools/eval_metrics.py logs/macmimic_s0/ckpt_001400 logs/macmimic_s0/ckpt_001800
```

`macmimic` reaches the strict target at iteration 1400-1500, so `--iterations 1800` is enough to see it.
`macmimic_v1` the same way, with `macmimic_v1` as the preset and the checkpoints of iterations 1700 and 2000.

How the presets were found, with every rejected variant: [docs/macmimic_hillclimb.md](docs/macmimic_hillclimb.md).

## <a id="wuji-hand-in-hand-cube-reorientation"></a>Wuji Hand 2: in-hand cube reorientation

Dex-Supermimic has three tasks, each in its own section here: this one,
[Hand 1's cube reorientation](#wuji-hand-1-in-hand-cube-reorientation) and [Hand 2's pen spin](#wuji-hand-2-pen-spin).

The task of [Dex-Supermimic](https://github.com/CumulusAlpha/Dex-Supermimic) on Wuji's Hand 2, as Wuji's
`WujiHand2_Reorient_50Hz` defines it: a 20-joint robot hand, its mount tilted at random each episode, turns a 5.4 cm
cube in its palm to a random target orientation. A goal counts when the cube stays within 0.2 rad of the target for
13 steps (0.26 s); 50 steps later the next target appears. Physical parameters (masses, friction, joint gains and
damping, the cube's size) and encoder offsets are randomized, the cube is pushed at random, the observations are
noisy, and an episode ends when the cube leaves the hand (or after 50 s).

Evaluation: `python -m supermimic_mlx.dex.evaluate --ckpt <ckpt> --envs 64 --steps 2000 --seeds 0 1`, Dex-Supermimic's
evaluator protocol in this simulator: 64 worlds x 2,000 control steps (40 s) at the final curriculum level, the
training task's randomization, pushes and terminations, deterministic actions, two evaluation seeds (shown as seed 0
/ seed 1). Goals and drops per world-minute. The reference is Dex-Supermimic's released Hand 2 policy
(`model_hand2_reorient_8000`, 8,000 iterations on an NVIDIA GPU), scored by the same evaluator in this simulator;
it scores the same in Dex-Supermimic's own evaluator (13.6-13.8 goals, 2.0-2.2 drops).

| Policy | Training on the M4 Pro | Goals / world-min | Drops / world-min |
|---|---|---|---|
| Dex-Supermimic's released policy | (NVIDIA GPU) | 13.59 / 13.97 | 1.66 / 2.46 |
| **`--preset macmimic25`, seed 0 (one run)** | **25.0 min** | **14.98 / 15.02** | **1.24 / 1.41** |
| `--preset macmimic30`, mean of 4 seeds | 30.0 min | 13.93 / 14.02 | 1.30 / 1.51 |
| `--preset macmimic`, seeds 0 / 1 | 2.9 h | 16.03 / 15.84, 13.85 / 13.29 | 1.43 / 1.52, 1.24 / 1.64 |

Means of the two evaluation seeds, as the project page charts them: `macmimic25` 15.0 goals and 1.3 drops per
world-minute (9 % more goals and 36 % fewer drops than the release), `macmimic30` 14.0 / 1.4, the release 13.8 / 2.1;
`macmimic` 15.9 and 13.6 goals in its two runs.

Each `macmimic25` and `macmimic30` run trained alone on the Mac for exactly 25 / 30 minutes of wall-clock time
(`--max_hours`; the checkpoints' own evaluations are not counted) and was then evaluated:

| Seed | `macmimic25` (25 min): iterations, goals, drops | `macmimic30` (30 min): iterations, goals, drops |
|---|---|---|
| 0 | 2,187: 14.98 / 15.02, 1.24 / 1.41 | 2,258: 15.45 / 15.75, 1.34 / 1.52 |
| 1 | not run | 2,260: 15.23 / 14.86, 1.29 / 1.57 |
| 2 | not run | 2,256: 10.73 / 11.65, 1.17 / 1.48 |
| 3 | not run | 2,257: 14.30 / 13.83, 1.41 / 1.48 |

- `macmimic25` was run on one seed. Seeds differ most in when the policy starts to reach goals (±300 iterations):
  at 30 minutes, `macmimic30`'s four seeds averaged the release's goal rate, but seed 2 reached only ~80 % of it, so
  a 25-minute run on another seed may fall short.
- `macmimic` (2.9 h) is Dex-Supermimic's method with this repository's first changes (a world model trained by Muon at
  8x the step size, 3 updates per iteration, a policy batch of 4,096). `macmimic30` adds the hand's points and their
  signed distances in the cube's frame as world-model inputs, the cube's 24-fold symmetry as augmentation, a 768-wide
  world model, 2,048 starts x 6 world-model updates, collection noise 0.5, a 4x policy step with a policy average, and
  the learner overlapped with the simulator. `macmimic25` adds two changes: the first episodes' ends spread over the
  episode length (otherwise every world times out together near iteration 1,000, just as goals start; with the spread,
  goals start ~90 iterations earlier), and the hand kinematics as one Metal kernel with a closed-form gradient (the
  same values). With the GPU also started on each piece of an update as soon as it is built (now for every preset), it
  runs 1.46 iterations per second where `macmimic30` was verified at 1.25.
- Everything is simulation; no policy here has run on a physical hand.

Reproduce (assets first: `bash tools/download_dex_assets.sh`):

```bash
uv run python -m supermimic_mlx.dex.train --preset macmimic25 --max_hours 0.4167 --seed 0 --log_dir logs/dex/macmimic25_s0
uv run python -m supermimic_mlx.dex.evaluate --ckpt logs/dex/macmimic25_s0/ckpt_<last iteration> --envs 64 --steps 2000 --seeds 0 1
```

How the presets were found, with every rejected variant and the profiles: [docs/dex_hillclimb.md](docs/dex_hillclimb.md).

## Wuji Hand 1: in-hand cube reorientation

Dex-Supermimic's Hand 1 task (`--task hand1-reorient`): the same cube reorientation on Wuji's Hand 1. Wuji registers
no 50 Hz Hand 1 task, so, as in Dex-Supermimic, Wuji's Hand 1 reorient config gets the same 50 Hz overrides as Hand 2;
the cube, the goals, the randomization, the pushes and the terminations are Hand 2's. The hand differs (Wuji Hand 1:
20 joints like Hand 2, but 21 bodies under the palm instead of 28 and actuators about 3x weaker than Hand 2's measured
gains), and with it the root and cube poses, the contact geoms and the reset pitch (`supermimic_mlx.dex.scene.SETUPS`).
The port checks are Hand 2's: every compiled scene field equals mjlab's compile of Wuji's Hand 1 scene
(`tests/test_dex_scene.py`), and every reward term equals upstream's on a dump of Dex-Supermimic's Hand 1 task with its
released policy (`tests/test_dex_parity.py`).

Evaluation: as Hand 2's (64 worlds x 2,000 control steps at the final curriculum level, two evaluation seeds shown as
seed 0 / seed 1; goals and drops per world-minute; the evaluator reads the task from the checkpoint's run). The
reference is Dex-Supermimic's released Hand 1 policy (`model_hand1_reorient_8000`, 8,000 iterations on an NVIDIA GPU),
scored by the same evaluator in this simulator; Dex-Supermimic's own evaluator gives it 14.51 / 13.73 goals and 0.61 /
0.54 drops, the same within noise (an evaluation counts only ~25-35 drops at these rates).

| Policy | Training on the M4 Pro | Goals / world-min | Drops / world-min |
|---|---|---|---|
| Dex-Supermimic's released Hand 1 policy | (NVIDIA GPU) | 13.9 / 13.9 | 0.82 / 0.59 |
| **`--preset macmimic25`, seed 0, 45 min (one run)** | **45.0 min** | **18.42 / 18.84** | **0.52 / 0.59** |
| `--preset macmimic25`, seed 0, 35 min | 35.0 min | 17.20 / 18.02 | 1.20 / 0.75 |
| `--preset macmimic25`, seed 0, 25 min | 25.0 min | 14.74 / 14.93 | 1.38 / 1.10 |

Means of the two evaluation seeds, as the project page charts them: 45 min 18.6 goals and 0.6 drops per world-minute
(34 % more goals than the release), 25 min 14.8 / 1.2, the release 13.9 / 0.7.

Each run is Hand 2's `macmimic25`, unchanged, on Hand 1, seed 0, stopped by `--max_hours` and evaluated at its last
checkpoint:

| Run | Wall-clock | Iterations | On the Mac at the same time |
|---|---|---|---|
| 45 min (`--max_hours 0.75`) | 45.0 min | 4,069 (1.51 it/s) | a concurrent CPU job |
| 35 min | 35.0 min | 3,194 | light CPU work only |
| 25 min | 25.0 min | 2,276 (1.52 it/s; Hand 2: 1.46) | nothing |

- The headline is one run (seed 0), as Hand 2's; its last checkpoint (`ckpt_004069`) is the one in the video.
- The 45-minute run trained beside a concurrent CPU job, so its wall time is not a clean solo timing (the hill-climb
  record reads it by iteration): 4,069 iterations at 1.51 it/s, where the solo 25-minute run ran at 1.52.
- At 25 minutes Hand 1 does not yet match the release: more goals (+6-7 %), but nearly twice its drops. Hand 1's drops
  fall with iterations and pass below the release's only after ~3,500 iterations; at 35 minutes (3,194) they are
  still above it. The 45-minute checkpoint is the first that also has fewer drops on
  average (lower on seed 0, equal on seed 1).
- Two levers for the grip, one run each, not adopted: `--failure_clip 0.3` with the actor step falling 4x -> 1x over
  iterations 2,000-3,200 (35 minutes alone: 17.84 / 18.31 goals, 0.91 / 0.52 drops: the release's mean drops, still
  above them on seed 0); 2,048 worlds instead of 1,024 (45 minutes: 18.49 / 18.42 goals, 0.84 / 0.68 drops: no help).
- Everything is simulation; no policy here has run on a physical hand.

Reproduce (assets first: `bash tools/download_dex_assets.sh`):

```bash
uv run python -m supermimic_mlx.dex.train --task hand1-reorient --preset macmimic25 --max_hours 0.75 --seed 0 --log_dir logs/dex/h1_m45_s0
uv run python -m supermimic_mlx.dex.evaluate --ckpt logs/dex/h1_m45_s0/ckpt_<last iteration> --envs 64 --steps 2000 --seeds 0 1
uv run python tools/render_dex.py --task hand1-reorient --ckpt logs/dex/h1_m45_s0/ckpt_<last iteration> --world 0 --distance 0.33 --seconds 24 --crf 26 --out hand1.mp4
```

How Hand 1 was set up, and every variant tried:
[docs/dex_hillclimb.md](docs/dex_hillclimb.md#hand-1-cube-reorientation-2026-11-26-all-three-dex-supermimic-tasks-on-macmimic)
(and the later Hand 1 entries in its pen section).

## Wuji Hand 2: pen spin

Dex-Supermimic's pen task (`--task hand2-pen-spin`, `supermimic_mlx.dex.pen`): Wuji's pen spin from wuji-mjlab, with
Dex-Supermimic's play termination. Hand 2, its wrist bolted to a fixed mount, spins a 25 cm pen (14.9 mm x 250 mm)
along Wuji's retargeted recordings of human pen spinning (recipe 03, continuous spins about several axes: 9 clips), one
clip frame per 50 Hz control step. The policy adds a smoothed correction to the clip's joint angles and is rewarded for
the pen's position and shaft direction, the hand's link positions and joint angles, smooth actions and low torque. An
episode is completed at its clip's end; it is a drop when the pen strays more than 5 cm or 60 deg from the reference
pen. In training the hand's and the pen's physical parameters (the pen's size among them) are randomized, the policy
sees the pen through a simulated camera (a calibration bias, jitter, a one-step lag and dropouts) and noisy
observations, and an adaptive sampler starts episodes where the policy tends to fail. The task's curriculum, which adds
pen pushes, fingertip bumps, joint freezes and reset noise, starts only at 40,000 simulator steps per world: neither
the release (20,064) nor these runs (30,064) reach it, so both train, and are evaluated here, without them.

Port checks: the scene equals mjlab's compile field by field; all 8 reward terms, the terminations, the controller,
the reference equal upstream's on a 16-world x 400-step dump (to 1.5e-5), and the critic observation too (to 1e-4).

Evaluation: `python -m supermimic_mlx.dex.pen.evaluate --ckpt <ckpt> --mode trained play --seeds 0 1 2 3`, the
protocol of Dex-Supermimic's pen evaluation in this simulator: 64 worlds x 2,000 control steps (40 s), the actor in
fp32, deterministic actions, four evaluation seeds (means shown; per-seed values in brackets). Two modes:

- trained: the training task as above, at the curriculum level training ended on (0). Clips completed and drops per
  world-minute, and the pen's position error (cm) and shaft-angle error (deg) to the reference pen, over every world
  and step.
- play: Dex-Supermimic's play configuration: clips from their first frame (after a 1 s hold), no randomization,
  disturbances or observation noise, the true pen pose instead of the camera, a drop only when the pen is 0.20 m off.
  Deterministic, it tests which of the 9 clips a policy can spin through. Shown: the share of clips completed (the
  release fails one clip, clip 6, every time and scores 85 %).

The reference is Dex-Supermimic's released pen policy (`model_hand2_pen_spin_8000`, 8,000 iterations on an NVIDIA GPU),
scored by the same evaluator. In this simulator it scores as in Dex-Supermimic's own evaluator (evaluation seeds 0 / 1,
means; upstream's evaluator in brackets): 4.11 (3.86) clips and 1.50 (1.73) drops per world-minute, 1.15 (1.12) cm,
8.0 (8.2) deg, play 85 % (83 %). Over 10 evaluation seeds its drops average 1.66 (sd 0.43): a single seed's drop rate
is noisy.

| Policy | Training on the M4 Pro | Clips / world-min | Drops / world-min | Position | Shaft | Play completed |
|---|---|---|---|---|---|---|
| Dex-Supermimic's released pen policy | (NVIDIA GPU) | 4.26 | 1.44 | 1.16 cm | 8.2 deg | 85 % |
| **`--preset pen_macmimic12k`, mean of 3 runs** | **2.1 h** (12,000 iterations) | **4.04** | **0.92** | **0.87 cm** | **6.1 deg** | **95 %** |

Against the release: 0.64x its drops (about a third fewer) and closer tracking of the reference pen, ~5 % fewer clips
per minute (the release spins slightly faster), and play at or above the release's in every run. Per run, at the
pre-registered checkpoint (each run's last, 12,000 iterations):

| Run | Clips / world-min | Drops / world-min (evaluation seeds 0 / 1 / 2 / 3) | Position | Shaft | Play completed |
|---|---|---|---|---|---|
| seed 0 | 4.13 | 0.79 (0.07 / 2.13 / 0.42 / 0.54) | 0.85 cm | 5.6 deg | 100 % (all four evaluation seeds) |
| seed 1 | 3.93 | 0.85 (0.38 / 1.73 / 1.01 / 0.28) | 0.87 cm | 6.1 deg | 100 % (all four) |
| seed 2 | 4.07 | 1.13 (1.50 / 1.48 / 0.84 / 0.70) | 0.90 cm | 6.5 deg | 85 % (82 / 88 / 83 / 86) |
| release | 4.26 | 1.44 (1.05 / 1.95 / 1.15 / 1.59) | 1.16 cm | 8.2 deg | 85 % (81 / 88 / 83 / 86) |

The headline checkpoint, each run's last (12,000), was fixed before any result came in. The bar set before these runs,
from the release in this simulator: clips >= ~3.9, drops <= ~1.7, position <= ~1.1 cm, shaft <= ~8 deg, play >= ~83 %;
all three runs meet every one. The curve (same protocol; clips / drops / play completed):

| Run | 10,000 iterations | 11,000 | 12,000 (headline) |
|---|---|---|---|
| seed 0 | 4.01 / 1.44 / 85 % | 3.60 / 1.01 / 100 % | **4.13 / 0.79 / 100 %** |
| seed 1 | 3.90 / 1.92 / 69 % | 4.14 / 1.33 / 100 % | **3.93 / 0.85 / 100 %** |
| seed 2 | 4.02 / 2.12 / 51 % | 3.94 / 2.21 / 100 % | **4.07 / 1.13 / 85 %** |

`pen_macmimic12k` is `pen_macmimic` for 12,000 iterations with the actor's step multiplier falling from 4x to 1x and the
collection noise from 0.5 to 0.1, both linearly over the last 4,000 iterations. `pen_macmimic` carries over the cube
recipe's levers that apply to the pen: a 768-wide world model trained by Muon at 8x the step size, 6 world-model
updates and 2,048 imagined starts per iteration, collection noise 0.5, a 4x actor step with a policy average, the
learner overlapped with the simulator, bf16 and the kinematics kernel, on 1,024 worlds (not the cube's symmetry, its
hand-in-cube world-model inputs or the staggered first episodes).

- Training time: 2.1 h (124.9 min at 1.59 iterations per second, the checkpoints' own evaluations not counted, as for
  the cube's 25 minutes) for the 12,000 iterations alone on the Mac. The timed run is seed 0 re-run alone on the M4 Pro;
  training is deterministic, and its train log and `ckpt_012000` are byte-identical to `pen_m12k_s0`'s, so the time
  belongs to the evaluated seed-0 run and to the video's policy. The Mac was otherwise not idle (other processes, not
  training). The three evaluated runs trained concurrently, three at once on the Mac: 5.8 h each.
- The anneal is what brought the drops down. `pen_macmimic` for 8,000 iterations dropped the pen 2-3x as often as the
  release (two runs: 3.42 and 4.40 drops per world-minute, evaluation seeds 0 / 1, where the release scores 1.50), and
  so did Dex-Supermimic's own recipe in this port (`pen_dexsupermimic` as first committed, before its precision layout
  and hold-out starts: 3.23 / 3.40); an independent audit found no
  logic difference from upstream's training path. Two runs continued to 12,000 iterations at a constant step and noise
  reached ~2 (1.93 and 2.29); with the late anneal, the three runs above average 0.92.
- The trainer's own checkpoint evaluations (its log and `eval.csv`) run the actor in bf16; they are not comparable with
  these fp32 reference evaluations and are not reported.
- Neither policy trained with the curriculum's pushes, bumps or joint freezes, and the bar above does not test them;
  the `final` mode below does.

`final` mode, reported and not part of the bar: curriculum level 1 (wrenches on the pen, bumps, joint freezes, reset
noise), which neither policy met in training; 64 worlds x 2,000 steps, evaluation seeds 0-3
(`python -m supermimic_mlx.dex.pen.evaluate --ckpt <ckpt> --mode final --seeds 0 1 2 3`). Under disturbances neither saw,
our policies drop the pen about half as often as the release.

| Policy | Clips / world-min | Drops / world-min | Completed | Position | Shaft |
|---|---|---|---|---|---|
| Dex-Supermimic's released pen policy | 3.29 | 6.85 | 32 % | 1.35 cm | 10.6 deg |
| `pen_macmimic12k` seed 0 | 4.01 | 3.06 | 57 % | 1.00 cm | 7.6 deg |
| `pen_macmimic12k` seed 1 | 4.21 | 2.38 | 64 % | 0.97 cm | 7.4 deg |
| `pen_macmimic12k` seed 2 | 3.57 | 4.42 | 45 % | 1.01 cm | 8.4 deg |
| **`pen_macmimic12k`, mean of 3 runs** | **3.93** | **3.29** | **55 %** | **0.99 cm** | **7.8 deg** |
- The pen-spin clips are Wuji's: `tools/download_dex_assets.sh` downloads them from wuji-mjlab's release assets and
  checks each against its sha256. This repository does not include or redistribute them.
- Everything is simulation; no policy here has run on a physical hand.

Reproduce (assets first: `bash tools/download_dex_assets.sh`, which also fetches the pen-spin clips):

```bash
uv run python -m supermimic_mlx.dex.train --task hand2-pen-spin --preset pen_macmimic12k --seed 0 --log_dir logs/dex/pen_m12k_s0
uv run python -m supermimic_mlx.dex.pen.evaluate --ckpt logs/dex/pen_m12k_s0/ckpt_012000 --mode trained play --seeds 0 1 2 3
uv run python tools/render_pen.py --ckpt logs/dex/pen_m12k_s0/ckpt_012000 --mode play --seconds 20 --crf 26 --out pen.mp4
```

The project page's pen video is the last command's output for seed 0's run (play mode, world 0: mean position error
0.71 cm, no episode ended).

How the recipe was found, with every rejected variant:
[docs/dex_hillclimb.md](docs/dex_hillclimb.md#pen-spin-hand-2-hand2-pen-spin-2026-11-26).
