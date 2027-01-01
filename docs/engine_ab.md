# Does another physics engine hold grasps better?

The same policies, in the same scene, in four engines: MuJoCo, MuJoCo Warp (also Newton's rigid-body solver), SuperDex
Physics and Newton Kamino. Measured in December 2026 on a Core Ultra 9 285K (24 threads) and an RTX 5090.

**Answer.** Yes, on cube reorientation. SuperDex and Kamino, two unrelated contact solvers, drop the cube 8 to 18 times
less often than MuJoCo on the two stronger policies, and 2 to 4 times less often on the weakest (Kamino was only run
without randomization). MuJoCo Warp drops it as often as MuJoCo. Part of the gap is MuJoCo's settings: splitting its 10 ms
step in four cuts drops by 35 to 60 %. Adding elliptic cones, torsional friction and stiff contacts brings it close to the
others without randomization, at the cost of goals. Under randomization the best MuJoCo setting tried still drops 2 to 5
times as often as SuperDex.
SuperDex costs about 80 times as much per world-step as CPU MuJoCo, so finer MuJoCo steps are the cheaper remedy.

## What this does and does not show

- The task is Hand 2 cube reorientation, **not DexGO**, whose code and checkpoints were not available on this machine.
- The policies were trained in MuJoCo, three training seeds (s0, s1, s2). The intervals cover the 128 worlds of one evaluation seed.
- Fewer drops is not the same as more realistic. There is no hardware measurement here; the independent evidence is that a
  hard-contact solver (Kamino) and a compliant one (SuperDex) agree with each other and not with MuJoCo at 10 ms.
- Why MuJoCo drops more is not isolated. The time step is the largest single factor found.

## Policy A/B

128 worlds, 2000 control steps of 20 ms (40 s), same seed; goals and drops per minute, drops with a 95 %
bootstrap interval over worlds. SuperDex runs 100 Newton iterations unless noted. "Elliptic 10" is DexGO's contact setting
(elliptic cone, impratio 10). "5 ms contacts" is `solref` 0.005 instead of 0.02.

### No randomization

| engine | s1 goals | s1 drops | s2 goals | s2 drops | s0 goals | s0 drops |
|---|---|---|---|---|---|---|
| MuJoCo (task settings) | 19.3 | 0.63 [0.46, 0.82] | 16.7 | 0.46 [0.32, 0.62] | 6.0 | 0.30 [0.19, 0.43] |
| MuJoCo Warp | 19.4 | 0.56 [0.41, 0.72] | 16.5 | 0.53 [0.38, 0.69] | 6.9 | 0.20 [0.12, 0.29] |
| MuJoCo: 4 substeps | 18.6 | 0.32 [0.20, 0.46] | 15.8 | 0.30 [0.19, 0.43] | 6.4 | 0.19 [0.08, 0.30] |
| MuJoCo: elliptic 10 | 19.8 | 0.55 [0.39, 0.73] | 18.2 | 0.54 [0.39, 0.70] | 7.0 | 0.38 [0.25, 0.50] |
| MuJoCo: torsional | 19.1 | 0.33 [0.21, 0.46] | 17.0 | 0.39 [0.28, 0.52] | 5.4 | 0.21 [0.13, 0.30] |
| MuJoCo: 4 substeps + 5 ms contacts | 17.3 | 0.25 [0.14, 0.35] | – | – | – | – |
| MuJoCo: elliptic 10 + noslip 5 | 19.9 | 0.40 [0.27, 0.55] | – | – | – | – |
| MuJoCo: elliptic 10 + torsional | 20.3 | 0.34 [0.21, 0.47] | 18.0 | 0.29 [0.19, 0.42] | 4.8 | 0.26 [0.15, 0.38] |
| MuJoCo: 4 substeps + 5 ms contacts + elliptic 10 + torsional | 18.0 | 0.11 [0.05, 0.18] | 14.7 | 0.08 [0.02, 0.15] | 3.9 | 0.15 [0.07, 0.25] |
| SuperDex, default contact | 21.2 | 0.08 [0.02, 0.15] | 19.5 | 0.05 [0.01, 0.09] | 7.3 | 0.14 [0.06, 0.23] |
| SuperDex, default contact, 4 iterations | 21.1 | 0.06 [0.01, 0.12] | – | – | – | – |
| SuperDex, stiff contact | 20.2 | 0.04 [0.00, 0.08] | – | – | – | – |
| SuperDex, tight contact | 21.3 | 0.02 [0.00, 0.06] | – | – | – | – |
| Newton Kamino | 17.8 | 0.06 [0.01, 0.12] | 15.5 | 0.05 [0.01, 0.09] | 6.6 | 0.15 [0.08, 0.23] |

### With domain randomization

Kamino has no per-world parameters in this adapter and is left out.

| engine | s1 goals | s1 drops | s2 goals | s2 drops | s0 goals | s0 drops |
|---|---|---|---|---|---|---|
| MuJoCo (task settings) | 15.5 | 1.62 [1.27, 2.03] | 12.5 | 1.51 [1.11, 1.99] | 5.0 | 0.94 [0.70, 1.21] |
| MuJoCo Warp | 15.5 | 1.52 [1.15, 1.98] | 12.6 | 1.51 [1.16, 1.92] | 4.3 | 0.82 [0.55, 1.14] |
| MuJoCo: 4 substeps | 15.6 | 0.68 [0.49, 0.88] | 12.1 | 0.81 [0.59, 1.04] | 4.5 | 0.60 [0.42, 0.77] |
| MuJoCo: elliptic 10 | 16.7 | 1.61 [1.27, 1.98] | 14.2 | 1.41 [1.08, 1.73] | 5.3 | 1.03 [0.76, 1.34] |
| MuJoCo: torsional | 15.4 | 1.50 [1.16, 1.89] | 12.1 | 1.39 [1.10, 1.71] | 4.5 | 0.75 [0.54, 0.97] |
| MuJoCo: elliptic 10 + torsional | 16.7 | 1.41 [1.05, 1.79] | 13.8 | 1.17 [0.93, 1.46] | 4.6 | 0.54 [0.34, 0.75] |
| MuJoCo: 4 substeps + elliptic 10 + torsional | 16.3 | 0.47 [0.30, 0.64] | 13.8 | 0.52 [0.35, 0.70] | 4.3 | 0.43 [0.28, 0.61] |
| SuperDex, default contact | 17.8 | 0.09 [0.04, 0.16] | 14.7 | 0.13 [0.06, 0.21] | 5.5 | 0.23 [0.12, 0.35] |
| SuperDex, default contact, 4 iterations | 18.1 | 0.14 [0.07, 0.22] | – | – | – | – |
| SuperDex, tight contact | 18.0 | 0.16 [0.08, 0.26] | – | – | – | – |

- DexGO's elliptic cone and impratio 10 give more goals in all six comparisons (intervals apart in three), but no
  measurable change in drops.
- Without randomization torsional friction alone also cuts drops; with it the effect is within the noise, and the substeps
  do most of the work.
- Stiff 5 ms contacts give MuJoCo's fewest drops but cost goals.

### Contact force and slip

| s1, no randomization | hand force median / p95 [N] | fingertip force median / p95 [N] | tips touching | slip median / p95 [mm/s] |
|---|---|---|---|---|
| MuJoCo (task settings) | 7.4 / 20.3 | 1.6 / 8.0 | 1.4 | 38.1 / 265.1 |
| MuJoCo Warp | 7.6 / 20.0 | 1.7 / 7.9 | 1.43 | 37.8 / 264.3 |
| MuJoCo: 4 substeps | 7.9 / 20.9 | 1.7 / 8.0 | 1.33 | 32.7 / 200.0 |
| MuJoCo: elliptic 10 | 8.2 / 20.4 | 1.8 / 8.0 | 1.47 | 26.5 / 232.0 |
| MuJoCo: torsional | 7.6 / 20.5 | 1.7 / 8.1 | 1.4 | 42.8 / 270.6 |
| MuJoCo: 4 substeps + 5 ms contacts | 7.5 / 25.5 | 0.9 / 9.6 | 0.85 | 13.8 / 186.7 |
| MuJoCo: elliptic 10 + noslip 5 | 8.2 / 20.5 | 1.8 / 8.1 | 1.46 | 26.6 / 238.7 |
| MuJoCo: elliptic 10 + torsional | 8.1 / 20.5 | 1.8 / 8.2 | 1.44 | 27.6 / 252.0 |
| MuJoCo: 4 substeps + 5 ms contacts + elliptic 10 + torsional | 8.3 / 27.7 | 1.1 / 9.6 | 0.85 | 9.3 / 163.2 |
| SuperDex, default contact | 8.1 / 19.1 | 1.3 / 6.6 | 1.91 | 29.6 / 157.7 |
| SuperDex, default contact, 4 iterations | 8.7 / 19.8 | 1.4 / 6.8 | 1.88 | 21.0 / 119.3 |
| SuperDex, stiff contact | 8.7 / 22.7 | 1.5 / 7.8 | 1.4 | 20.8 / 134.6 |
| SuperDex, tight contact | 8.4 / 19.3 | 1.3 / 6.4 | 1.88 | 28.7 / 157.2 |

Kamino's contact forces are not read out. With default and tight contacts SuperDex has more fingertips on
the cube (1.9 against 1.4), and its 95th percentile slip is lower than the task-setting MuJoCo's at similar force.

## Pinch test

Two fingers press a block with 2 N each (friction 0.7) while it is pulled at a fraction of the friction limit. Creep in mm/s;
a correct solver holds below 1 and slips above (`tools/engine_grasp.py`).

| solver (10 ms step) | 0.25 | 0.5 | 0.75 | 0.9 | 1.1 |
|---|---|---|---|---|---|
| MuJoCo, pyramidal (task) | 3.54 | 7.07 | slips | slips | slips |
| MuJoCo, elliptic | 1.57 | 3.14 | 4.71 | 5.65 | slips |
| MuJoCo, elliptic, impratio 10 | 0.16 | 0.31 | 0.47 | 0.56 | slips |
| MuJoCo, elliptic, impratio 10, noslip 5 | 0.00 | 0.00 | 0.00 | 0.00 | slips |
| MuJoCo, elliptic, impratio 100 | 0.02 | 0.03 | slips | 0.06 | slips |
| Newton Kamino | 0.00 | 0.00 | 0.00 | 0.00 | slips |
| Newton XPBD | slips | slips | slips | slips | slips |
| SuperDex default, 4 iterations | 1.38 | 3.03 | 5.19 | 6.96 | 10.80 |
| SuperDex default, 100 iterations | 1.38 | 3.03 | 5.19 | 7.19 | slips |
| SuperDex tight, 4 iterations | 0.14 | 0.29 | 0.48 | 0.66 | 1.06 |
| SuperDex tight, 100 iterations | 0.14 | 0.29 | 0.48 | 0.66 | slips |
| SuperDex stiff, 4 iterations | 0.14 | 0.28 | 0.47 | 0.65 | 1.01 |
| SuperDex stiff, 100 iterations | 0.14 | 0.28 | 0.47 | 0.65 | slips |

- MuJoCo's pyramidal cone loses the grip from 0.75 of the limit in this pull direction. The elliptic cone fixes that, and
  impratio 10 cuts creep tenfold. DexGO's setting already does well in this test, so creep is not the
  likely cause of its drops. Impratio 100 slipped once below the limit at 10 ms.
- SuperDex's default of 4 iterations holds pulls **above** the limit, which is artificial grip. 100 iterations slips correctly
  at 10 ms, but at 2 ms its tight and stiff contacts still over-hold at 1.1. The policy runs use 10 ms.
- XPBD does not hold the block at any load and was not taken further.

## Speed

Physics world-steps per second, median [min–max], following LitchiCore's protocol: same step and controls, a fresh process per
size, setup and first step apart (`tools/engine_speed.py`). With 4 substeps a world-step is 2.5 ms, so the cost per simulated
second is 3.2 times (CPU) and 3.7 times (Warp) that of one step at 4096 worlds.

| engine | 1 | 64 | 512 | 4096 | µs per world-step at 4096 | setup + first step at 4096 [s] |
|---|---|---|---|---|---|---|
| MuJoCo (24 CPU threads)* | 33,317 [33,014–33,518] | 283,023 [219,442–329,178] | 384,399 [373,381–388,859] | 435,589 [432,529–439,265] | 2.30 | 0.05 + 0.01 |
| MuJoCo, 4 substeps* | 40,706 [40,628–40,808] | 366,235 [338,645–379,082] | 502,004 [498,029–505,713] | 543,900 [530,330–546,237] | 1.84 | 0.05 + 0.04 |
| MuJoCo Warp (GPU) | 1,600 [1,592–1,627] | 63,222 [61,456–65,763] | 365,507 [353,579–380,910] | 1,150,049 [1,107,503–1,163,149] | 0.87 | 1.02 + 0.57 |
| MuJoCo Warp, 4 substeps | 1,944 [1,845–2,011] | 74,631 [70,847–75,115] | 422,214 [412,577–423,593] | 1,238,953 [1,237,027–1,242,249] | 0.81 | 1.02 + 0.62 |
| SuperDex, 100 iterations (24 workers)* | 789 [775–794] | 2,604 [2,574–2,655] | 3,927 [3,766–3,950] | 5,228 [5,161–5,359] | 191.28 | 23.58 + 1.11 |
| Newton Kamino (GPU) | 102 [96–106] | 2,560 [2,541–2,588] | out of memory | out of memory | – | – |

\* **Not solo.** Another job kept five CPU threads busy at the start and two at the end, so CPU rows understate the engine. The GPU was
otherwise idle. Kamino's row includes PD torques computed on the host. Its default contact capacity needs 5.5 GB at 64 worlds
and does not fit 32 GB at 512; a tighter capacity was not tried.

## Whole-body check

`macmimic_s0`, 40 G1 clips: MuJoCo 0.845 normalized return, 0 failed; SuperDex (100 iterations) 0.758, 2 failed
(`dance1_subject1`, `fallAndGetUp1_subject5`). SuperDex's advantage on the hand does not carry over to this task.
Making this run needed fixes in `sdx.py`: the torque limit was read as an angle, the foot spheres were dropped, so the feet
had no contact, and self-collision was on.

## Suggested next steps for DexGO

1. Evaluate the current checkpoint with its physics step split in four. This needs no training. If DexGO already steps at
   2.5 ms or less, expect little from it.
2. Add torsional friction (`condim` 4) on top.
3. If drops fall, fine-tune or train with those settings; whether training there helps was not tested.

## Reproduce

SuperDex: `uv sync --extra superdex`. Warp and Kamino need an environment of their own with `newton`, `mujoco-warp`, `mlx` and
`scipy`, and `PYTHONPATH=src`.

    python tools/engine_ab.py --ckpt CKPT --engine superdex --randomize
    python tools/engine_ab.py --ckpt CKPT --engine mujoco --substeps 4 --elliptic 10 --condim 4
    python tools/engine_grasp.py --engine superdex
    python tools/engine_speed.py --engine warp --worlds 4096
    python -m pytest tests/test_dex_engines.py
