# MacMimic

<p align="center"><img src="docs/assets/macmimic.gif" width="640" alt="The simulated Unitree G1, in white, doing a cartwheel and getting up from the floor next to the human reference motion, in blue"></p>

**A simulated Unitree G1 learns to track 40 human motions in 22 minutes on a MacBook Pro, 2x faster than a BlinkMimic
port on the same Mac.** MacMimic trains whole-body motion tracking end to end on Apple silicon: MuJoCo simulates 4,096
robots on the CPU while MLX trains a differentiable world model and the policy on the GPU. No CUDA, no PyTorch, no cloud.

MacMimic is BlinkMimic's algorithm (SuperMimic's method, refined), run with XMimic's overlap of simulator and learner,
and tuned for a Mac.

New: dexterous manipulation. On the same Mac, simulated Wuji robot hands learn Dex-Supermimic's three in-hand tasks:
Hand 2 turns a cube to any orientation in 25 minutes and Hand 1 in 45, both with more goals per minute than
Dex-Supermimic's released policies and fewer drops on average, and Hand 2 learns to spin a pen in 2.1 h,
dropping it about a third less often than the release ([below](#dexterous-manipulation-three-wuji-hand-tasks)).

[Project page](https://air23zj.github.io/macmimic/) · [Results](RESULTS.md) ·
[What worked and what didn't](docs/macmimic_hillclimb.md) · [the hand's](docs/dex_hillclimb.md) · [other physics engines](docs/engine_ab.md)

## Results

<p align="center"><img src="docs/assets/time_to_target.png" width="760" alt="Minutes to the benchmark target on one MacBook Pro: MacMimic 21.6 minutes (mean of 3 runs), BlinkMimic port 44 minutes, XMimic port not reached in 57 minutes"></p>

MacBook Pro, M4 Pro, 48 GB. Target: average evaluation return of at least 0.82 with none of the 40 clips failing,
held for three checkpoints in a row.

| Preset | Runs | Time to target | Iteration |
|---|---|---|---|
| `macmimic` | 3 seeds | 21.0 / 21.3 / 22.5 min, mean 21.6 | 1400 / 1400 / 1500 |
| `macmimic_v1` (first version) | 3 seeds | 27.9 / 29.2 / 30.1 min, mean 29.05 | 1600 / 1700 / 1700 |
| `blinkmimic` (this repository's port) | 1 | 44.0 min | 1600 |
| `xmimic` (this repository's port) | 1 | not reached in 57 min | |

- The baselines are this repository's MLX ports, timed on the same Mac; this is not a comparison with the original CUDA
  code on an NVIDIA GPU.
- `macmimic` is 2.04x faster than the BlinkMimic port on the mean of three runs (one seed alone: 1.95x). The target is a
  threshold: at their target checkpoints BlinkMimic tracks somewhat better (return 0.847, 3.9 cm body position error)
  than `macmimic` (0.822, 4.4 cm). Tracking metrics for every checkpoint shown are in [RESULTS.md](RESULTS.md).
- Everything is simulation; the policy has not been run on a physical robot.

## Dexterous manipulation: three Wuji hand tasks

<p align="center"><img src="docs/assets/hand.gif" width="270" alt="The simulated Wuji Hand 2 turning a coloured cube in its palm to match a translucent goal cube beside it"> <img src="docs/assets/hand1_poster.jpg" width="270" alt="The simulated Wuji Hand 1 holding a coloured cube in its palm, a translucent goal cube beside it"> <img src="docs/assets/pen_poster.jpg" width="270" alt="The simulated Wuji Hand 2 balancing a white pen across its fingers, a translucent green reference pen just below it"></p>

**The same Mac trains simulated Wuji robot hands on Dex-Supermimic's three in-hand tasks, and each policy drops its
cube or pen less often, on average, than Dex-Supermimic's released policy for that task: Hand 2 turns a cube to any
target orientation in 25 minutes, Hand 1 in 45, and Hand 2 learns to spin a pen in 2.1 h.** The tasks and
method are [Dex-Supermimic](https://github.com/CumulusAlpha/Dex-Supermimic)'s (SuperMimic's world-model learning
applied to in-hand manipulation); `supermimic_mlx/dex/` is this repository's own MLX implementation of them on CPU
MuJoCo, with the task definitions of Wuji's [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab). Videos of all
three: [project page](https://air23zj.github.io/macmimic/#hand).

| Cube reorientation | Training | Goals / world-min | Drops / world-min |
|---|---|---|---|
| Hand 2: Dex-Supermimic's released policy | 8,000 iterations, NVIDIA GPU | 13.59 / 13.97 | 1.66 / 2.46 |
| Hand 2: `macmimic25` (this repository), one run | **25 min**, M4 Pro | **14.98 / 15.02** | **1.24 / 1.41** |
| Hand 2: `macmimic30`, mean of 4 seeds | 30 min, M4 Pro | 13.93 / 14.02 | 1.30 / 1.51 |
| Hand 1: Dex-Supermimic's released policy | 8,000 iterations, NVIDIA GPU | 13.9 / 13.9 | 0.82 / 0.59 |
| Hand 1: `macmimic25` for 45 min, one run | **45 min**, M4 Pro | **18.42 / 18.84** | **0.52 / 0.59** |
| Hand 1: `macmimic25` for 25 min, one run | 25 min, M4 Pro | 14.74 / 14.93 | 1.38 / 1.10 |

| Pen spin (Hand 2) | Training | Clips / world-min | Drops / world-min | Position / shaft error | Play completed |
|---|---|---|---|---|---|
| Dex-Supermimic's released policy | 8,000 iterations, NVIDIA GPU | 4.26 | 1.44 | 1.16 cm / 8.2 deg | 85 % |
| `pen_macmimic12k` (this repository), mean of 3 runs | **2.1 h**, M4 Pro | 4.04 | **0.92** | **0.87 cm / 6.1 deg** | **95 %** |

- In each task both policies are scored by the same evaluator in this simulator, and the released policies score
  about the same in Dex-Supermimic's own evaluator. The cube: Dex-Supermimic's protocol, 64 worlds x 40 s at the final
  curriculum level, two evaluation seeds shown as seed 0 / seed 1. The pen: 64 worlds x 40 s of the training task,
  means of four evaluation seeds; "play" spins every clip from its start without randomization or sensor noise, and
  counts the share completed. Per-seed results and the protocols in RESULTS.md:
  [Hand 2](RESULTS.md#wuji-hand-2-in-hand-cube-reorientation), [Hand 1](RESULTS.md#wuji-hand-1-in-hand-cube-reorientation),
  [the pen](RESULTS.md#wuji-hand-2-pen-spin).
- Hand 2's runs trained alone on the Mac for exactly 25 (30) minutes of wall-clock time. `macmimic25` was run on one
  seed; runs differ mostly in when the policy starts reaching goals, and at 30 minutes one of four seeds reached only
  ~80 % of the release's goal rate, so another seed may fall short at 25 minutes.
- Hand 1 runs Hand 2's `macmimic25` unchanged (one run per duration, seed 0). At 25 minutes it reaches more goals than
  the release but nearly twice its drops; its drops pass below the release's only after ~3,500 iterations. The
  45-minute run (4,069 iterations; trained beside a CPU job, at 1.51 it/s where the solo 25-minute run ran at 1.52)
  drops less often on average (as often on one of the two evaluation seeds).
- The pen: `pen_macmimic12k` anneals the policy's step and the collection noise over the last 4,000 of its 12,000
  iterations; without the anneal the drops stayed at 2-3x the release's. Each of three runs is scored at its last
  checkpoint, fixed in advance; all three drop less often and track the pen more closely than the release, with ~5 %
  fewer clips per minute (the release spins slightly faster). The time shown, 2.1 h, is the wall-clock time of
  the 12,000 iterations, run alone on the Mac; that run is seed 0 repeated and reproduces the evaluated seed-0 run exactly.
- How Hand 2 got from 2.9 hours to 25 minutes and the pen from 2-3x the release's drops to 0.64x, with every variant
  that did not help: [docs/dex_hillclimb.md](docs/dex_hillclimb.md).
- Everything is simulation; no policy here has run on a physical hand.

```bash
bash tools/download_dex_assets.sh   # Wuji Hand 1 / Hand 2 models, cube, pen, Wuji's pen-spin clips -> data/dex/ (not redistributed)
uv run python -m supermimic_mlx.dex.train --preset macmimic25 --max_hours 0.4167 --seed 0 --log_dir logs/dex/macmimic25_s0
uv run python -m supermimic_mlx.dex.evaluate --ckpt logs/dex/macmimic25_s0/ckpt_<last iteration> --envs 64 --steps 2000
uv run python tools/render_dex.py --ckpt logs/dex/macmimic25_s0/ckpt_<last iteration> --world 2 --distance 0.33 --out hand.mp4
# Hand 1: the same recipe for 45 minutes
uv run python -m supermimic_mlx.dex.train --task hand1-reorient --preset macmimic25 --max_hours 0.75 --seed 0 --log_dir logs/dex/h1_m45_s0
# the pen spin: 12,000 iterations
uv run python -m supermimic_mlx.dex.train --task hand2-pen-spin --preset pen_macmimic12k --seed 0 --log_dir logs/dex/pen_m12k_s0
uv run python -m supermimic_mlx.dex.pen.evaluate --ckpt logs/dex/pen_m12k_s0/ckpt_012000 --mode trained play --seeds 0 1 2 3
uv run python tools/render_pen.py --ckpt logs/dex/pen_m12k_s0/ckpt_012000 --mode play --seconds 20 --crf 26 --out pen.mp4
```

## Quickstart

```bash
git clone https://github.com/air23zj/macmimic && cd macmimic
uv sync
bash tools/download_data.sh                                  # 40 LAFAN1 clips retargeted to the G1 -> data/
uv run python tools/urdf_to_mjcf.py
bash scripts/train.sh macmimic logs/macmimic_s0 --seed 0     # 2000 iterations, ~30 min on an M4 Pro
uv run python -m supermimic_mlx.evaluate --run_dir logs/macmimic_s0 --min_it 1000
uv run python tools/time_to_target.py logs/macmimic_s0
```

## What is in this repository

The code started as a port of [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (which also contains a faithful
SuperMimic baseline) from mjlab / MuJoCo Warp / PyTorch + CUDA to Apple silicon. All presets share the simulator, MDP,
reward and evaluator, as upstream:

| upstream (RTX 4090) | here (M-series Mac) |
|---|---|
| mjlab scene, MuJoCo Warp, 4096 worlds on the GPU | the same scene built with plain MuJoCo (`supermimic_mlx/scene.py`, checked field by field against mjlab's compile), 4096 worlds stepped by `mujoco.batch` on the CPU thread pool, per-world randomized model fields and solver warm starts |
| PyTorch networks, `torch.compile`, CUDA graphs, bf16 autocast | MLX networks, `mx.compile` over each whole update (world model; BPTT policy + critic), bf16 matmuls where the GPU runs them faster |
| `torch.optim.Adam` / `torch.optim.Muon` | `supermimic_mlx/optim.py`, same arithmetic (tested against PyTorch) |

- `--preset macmimic` — MacMimic: `macmimic_v1` with the world model at 8x the step size and 3 instead of 5 updates per
  iteration (19 % less time per iteration), LayerNorm on bf16 activations, the step-size decay from iteration 800, and
  from iteration 400, when the probe sweeps make the CPU the bottleneck and leave the GPU slack, a policy batch of 1280
  with 10 % of the policy's imagined rollouts started where the probes find failures.
- `--preset macmimic_v1` — the first MacMimic (29 min): the `xmimic` preset retuned for time to target on a Mac.
  Policy batch 1024 instead of 2048 (38 % less time per iteration for ~200 more iterations), step-size decay from
  iteration 1100, policy average 0.99, evaluation probes from iteration 400 every 60 iterations on a worker thread,
  2000 iterations. What was tried on the way, including what did not work, is in
  [docs/macmimic_hillclimb.md](docs/macmimic_hillclimb.md).
- `--preset supermimic` — SuperMimic (Liao et al., arXiv:2610.28480): upstream `train.py` without flags (paper hyperparameters).
- `--preset blinkmimic` — BlinkMimic: upstream `PRESET[main]` (structured semi-implicit world model, mirror
  augmentation, Muon on policy and world model, policy EMA, reference-action skip, contact reward, failure- and
  evaluation-guided resets, policy batch 2048 with a decaying 4× policy LR, 3500 iterations).
- `--preset xmimic` — [XMimic](https://github.com/nico-bohlinger/xmimic): BlinkMimic's algorithm and hyperparameters with
  XMimic's actor | learner split mapped onto one Mac: the learner (world model, policy, critic) runs from a worker thread
  on its own GPU stream while the main thread steps the CPU simulator and the probe sweeps with the policy of the
  previous iteration (XMimic's one-iteration staleness).

## Automatic configuration per Mac

`supermimic_mlx/hw.py` detects the chip (M1 … M6, base / Pro / Max / Ultra), its cores and GPU memory at startup and
sets what only affects speed and memory: simulator threads (all cores), MLP matmul precision (`--precision auto`:
bf16, upstream's autocast, wherever a short micro-benchmark shows this GPU runs it at least as fast as fp32 — M1/M2
emulate bf16 and get fp32), BPTT checkpointing when the estimated learner peak plus the 3.6 GB replay buffer would not
fit the GPU's working set, and MLX's wired-memory limit. The choices are printed (`[hw] ...`) and stored in `args.json`.
Every setting can be forced by its flag (`--sim_threads`, `--precision`, `--checkpoint_bptt`).

Measured on an M4 Pro (14 CPU cores, 48 GB), BlinkMimic's algorithm, 4096 worlds:

| | it/s | 3500 iterations | GPU peak |
|---|---|---|---|
| fp32 | 0.57 | 102 min | 9.2 GB |
| `blinkmimic` (auto: bf16) | 0.65 | 90 min | 6.4 GB |
| `xmimic` (auto: bf16 + actor \| learner) | 0.72 | 81 min | 6.5 GB |

The learner is GPU-compute bound (the BPTT forward runs at ~5.7 TFLOPS, ~70 % of the bf16 matmul peak overall), so the
remaining time is the algorithm's arithmetic; `--profile` prints a per-phase breakdown, `tools/bench_learner.py` times
the pieces of the policy update.

## Setup

macOS on Apple silicon, or Linux with an NVIDIA GPU ([below](#linux-with-an-nvidia-gpu)); [uv](https://docs.astral.sh/uv/),
`curl`, `ffmpeg` (videos only).

```bash
uv sync
bash tools/download_data.sh                            # 40 G1-retargeted LAFAN1 clips + G1 description -> data/
uv run python tools/urdf_to_mjcf.py                    # G1 MJCF (free-floating pelvis)
uv run python tools/test_env.py                        # state round-trip, FK vs MuJoCo, reference playback
uv run --group dev pytest -q                           # unit tests
# optional: the mjlab reference scene for tests/test_scene.py (mjlab installs on macOS; only used here)
uv run --with mjlab python tools/build_scene_mjlab.py
```

### Linux with an NVIDIA GPU

The same commands run on Linux: `uv sync` installs MLX's CUDA 13 backend there (driver 580 or newer), and the simulator
stays on the CPU. What differs:

- **First run.** MLX compiles its CUDA kernels when they are first used, which takes several minutes per task. They are
  kept in `~/.cache/macmimic/mlx/<MLX version>` (`MLX_PTX_CACHE_DIR` overrides it), so later runs start at once.
- **Precision.** fp32 matmuls run in full fp32: `supermimic_mlx` sets `MLX_ENABLE_TF32=0`, because MLX's default on CUDA,
  TF32, puts errors of ~1e-4 into the kinematics. bf16 is not affected.
- **Memory.** The replay buffer is in host memory; only the learner has to fit on the GPU (`macmimic`: 5.2 GB peak).
- **Videos.** Without a display, set `MUJOCO_GL=egl`. An `ffmpeg` without libx264 (conda's) falls back to OpenH264.

Checked on an RTX 5090 with a Core Ultra 9 285K, **while other jobs were using the GPU and CPU**: compare the learning
per iteration with the Mac's, not the minutes.

| Run | RTX 5090 (shared machine) | M4 Pro |
|---|---|---|
| G1 `macmimic`, seed 0 | target at iteration 1300 (43 min); 0.845 return, 0 failed clips at 2000 | target at 1400-1500 (21-22.5 min) |
| Hand 2 cube `macmimic25`, seed 0 | 2,168 iterations in 25 min: 4.97 / 4.90 goals, 0.75 / 1.20 drops | 2,187 in 25 min: 14.98 / 15.02, 1.24 / 1.41 |
| the same, seed 1 | 2,200 iterations: 15.09 / 14.88 goals, 1.31 / 1.43 drops | not run |
| the same, seed 2 | 2,200 iterations: 12.16 / 12.68 goals, 1.55 / 1.52 drops | not run |

Goals and drops are per world-minute at evaluation seeds 0 / 1. Hand seed 0 started reaching goals only at ~2,000
iterations; that moment varies by seed ([RESULTS.md](RESULTS.md#wuji-hand-2-in-hand-cube-reorientation)). The pen spin
was only smoke-tested.

## Train, evaluate, render

```bash
bash scripts/train.sh blinkmimic logs/blinkmimic_s0 --seed 0     # 3500 iterations
bash scripts/train.sh xmimic logs/xmimic_s0 --seed 0
bash scripts/train.sh macmimic logs/macmimic_s0 --seed 0         # 2000 iterations, ~30 min on an M4 Pro
bash scripts/train.sh macmimic_v1 logs/macmimic_v1_s0 --seed 0   # the first version, ~35 min
bash scripts/train.sh supermimic logs/supermimic_s0 --seed 0 --iterations 16000
bash scripts/benchmark.sh logs/bench                              # all three, then evaluation and time to target
uv run python -m supermimic_mlx.evaluate --run_dir logs/blinkmimic_s0          # every checkpoint -> eval.csv
uv run python tools/time_to_target.py logs/blinkmimic_s0                       # minutes to return >= 0.82
uv run python tools/render.py --ckpt logs/blinkmimic_s0/ckpt_003500 --clip fallAndGetUp1_subject1 --out fall.mp4
# as on the project page: simulated from the clip's first frame, reference beside the robot
uv run python tools/render.py --ckpt logs/macmimic_s0/ckpt_001400 --clip dance1_subject1 --from_clip_start \
    --start_s 104.5 --seconds 5 --look studio --ghost side --azimuth 90 --out cartwheel.mp4
```

`python -m supermimic_mlx.evaluate --watch` evaluates checkpoints while a run trains (it slows the run down).

Checkpoints prune themselves: after each save (training) and each evaluation, the weights of every policy checkpoint
except the newest, the best evaluated ones (fewest failed clips then highest return, and highest return alone) and
those not yet evaluated are deleted (the evaluator prunes only on a standard run: every checkpoint, all clips, MuJoCo). Metadata and evaluation results (`eval.csv`, `ckpt_*_eval.json`) stay, so `tools/time_to_target.py` still
sees every checkpoint. `--keep_all_ckpts` (training and evaluation) keeps everything, e.g. to render an intermediate
checkpoint.

## What differs from upstream, and why

- **Simulator backend.** CPU MuJoCo instead of MuJoCo Warp, with the same model, options (5 ms implicitfast,
  pyramidal cone, Newton 100/50 iterations, tolerance 1e-6) and per-world state, including the solver warm start
  (cleared at resets, as MuJoCo Warp's reset does). Collision meshes are reduced to their convex-hull vertices
  (MuJoCo collides with the hulls anyway; the trajectories agree to round-off, 1e-7 over 4 s) — this makes per-world
  models cheap. Results are not bitwise equal to MuJoCo Warp (different solver implementation), and CPU MuJoCo is
  deterministic, so evaluation needs no replicas.
- **Ground friction.** Upstream sets the friction of the world body's geoms to the bottom of the randomization range,
  but mjlab's plane is a child body ("terrain"), so that set is empty and the ground keeps friction 1.0. This port
  keeps that behavior (MuJoCo takes the max of a contact pair, so the effective friction is in [1.0, 1.2]).
- **Systems flags.** `--cuda_graph`, `--collect_graph`, `--reset_masked`, `--graph_early`, `--fused_*`,
  `--compile_more`, `--no_sync`, `--eprobe_graph`, `--ckpt_light` are CUDA wall-clock engineering; they have no MLX
  counterpart (mx.compile covers the fusion). Their random-stream changes do not apply; the masked reset is the eager
  reset. `--eprobe_async` keeps its semantics (the sweep advances this many steps per iteration with a snapshot of the
  EMA policy taken when it starts, and its failures apply when it ends), run inline.
- **Precision.** MLP matmuls in bf16 with fp32 master weights, LayerNorm, heads and losses in fp32 (upstream's
  autocast), or fp32 on GPUs without fast bf16. Muon's Newton-Schulz iteration runs in fp32 (torch: bf16).
- **Memory.** `--checkpoint_bptt` recomputes each imagined step in the backward pass; chosen automatically from the
  GPU memory (the SuperMimic policy batch of 4096 needs ~15 GB in bf16 without it).
- **XMimic.** Its JAX/XLA engineering (whole iterations as one XLA program, multi-GPU layouts, bf16 kernels) is
  CUDA-specific; what carries over to one Mac is the actor | learner overlap. Its "fast learner" hoisting is available as
  `--fast_learner` but is slower under MLX (one large batched goal encoding compiles worse than the per-step one), so the
  preset leaves it off. XMimic's 256 constraint rows per world do not apply (CPU MuJoCo allocates per world as needed).

## Layout

```
src/supermimic_mlx/
  robots/g1.py      G1 constants (actuators, joints, bodies, randomization) and the LAFAN1 loader
  scene.py          the MuJoCo scene (= mjlab's), solver options
  sim.py            batched tracking simulator on mujoco.batch: resets, reset sampler, sim context xi
  kinematics.py     differentiable FK (MLX)          motion.py   reference library, goal features
  mdp.py            reward, termination, observation, critic features
  networks.py       world model, policy, critic      optim.py    Adam / Muon (torch semantics)
  buffer.py         replay buffer                    mirror.py   left-right mirror augmentation
  train.py          training (all presets)           evaluate.py checkpoint evaluation
  dex/              the Wuji hand: scene, task model (mdp.py), events, batched simulator, MLX kinematics with a
                    Metal kernel, world model / policy / critic learner, training (macmimic25, ...) and evaluation;
                    dex/pen/ the pen spin: environment, events, camera, clips, task model, learner, evaluation
tools/              data download, MJCF, mjlab reference scene, env check, render, time to target,
                    tracking metrics, failure diagnostics (probe_failmap.py, move_diag.py);
                    the hand's asset download, reference scenes, checkpoint conversion, render_dex.py, render_pen.py
docs/               project page (index.html, GitHub Pages) and the hill-climb records (humanoid, hand)
```

## Attribution and licenses

Code: MIT. Ported from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen, MIT), which builds on
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang, MIT) and
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (MIT); method: SuperMimic
([HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic), Apache-2.0; Liao et al. 2026), BeyondMimic
(reward, evaluation), SHAC / SuperTrack (learning through a differentiable model), Muon (Jordan et al. 2024; Liu et al.
2025). Simulation: [MuJoCo](https://mujoco.org) (Apache-2.0), [mjlab](https://github.com/mujocolab/mjlab) for the
reference scene. **Hand:** task and method of [Dex-Supermimic](https://github.com/CumulusAlpha/Dex-Supermimic) (reimplemented here; no
code of it is included, its repository has no license); task definitions from Wuji's
[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) (Apache-2.0) and scene assembly as
[mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0); the Wuji Hand models
([wuji-description](https://github.com/wuji-technology/wuji-description), MIT), the cube, the pen and Wuji's pen-spin
clips are downloaded at setup, not redistributed. Details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). **Data:** LAFAN1 motions by Ubisoft La Forge, CC BY-NC-ND 4.0; G1 retargets and description by Unitree
(BSD-3-Clause), via the Hugging Face dataset `lvhaidong/LAFAN1_Retargeting_Dataset`. The data are not included;
trained checkpoints and videos derived from LAFAN1 (including the media in `docs/assets/`) are for
non-commercial research use only.
