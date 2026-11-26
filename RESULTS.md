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

## Wuji hand: in-hand cube reorientation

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
  episode length (otherwise every world times out together near iteration 1,000, just as goals start), and the hand
  kinematics as one Metal kernel with a closed-form gradient (the same values). With the GPU also started on each
  piece of an update as soon as it is built (now for every preset), it runs 1.46 iterations per second where
  `macmimic30` was verified at 1.25.
- Everything is simulation; no policy here has run on a physical hand.

Reproduce (assets first: `bash tools/download_dex_assets.sh`):

```bash
uv run python -m supermimic_mlx.dex.train --preset macmimic25 --max_hours 0.4167 --seed 0 --log_dir logs/dex/macmimic25_s0
uv run python -m supermimic_mlx.dex.evaluate --ckpt logs/dex/macmimic25_s0/ckpt_<last iteration> --envs 64 --steps 2000 --seeds 0 1
```

How the presets were found, with every rejected variant and the profiles: [docs/dex_hillclimb.md](docs/dex_hillclimb.md).
