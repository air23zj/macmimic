# GPC on MacMimic: hill-climb record

The SuperGPC pipeline (super-gpc, Dollhouse Robotics, Apache-2.0) trained natively on MacMimic, on one M4 Pro
(48 GB). Goal: each stage's wall time to its pass bar, made as short as a multi-seed hill-climb can make it, against a
reference run of the same stage with super-gpc's own settings on this Mac. Design:
docs/superpowers/specs/2026-11-26-supergpc-macmimic-design.md; Stage 1 plan: docs/superpowers/plans/2026-11-28-gpc-stage1.md.

Rules (as for the humanoid and the hand): every headline time from a solo run on this Mac; candidates judged on 3 seeds;
at most 3 runs share the Mac; runs are deterministic per seed, so a solo re-run reproduces a shared run's checkpoints.

## Stage 1: the tracker

Pass bar: MacMimic's strict tracking target on LAFAN1 (normalized return >= 0.82, no failed clip, 3 checkpoints in a
row), and the `gpc_tracker` preset's 3-seed mean at least the reference run's on return and failed clips; a faster
variant is accepted only with evaluation token perplexity (`tok_ppl`) >= 80 % of the reference's.

Presets (src/supermimic_mlx/train_args.py): `gpc_tracker` = `macmimic` + 16 x 7 FSQ code, proprioception-only decoder,
robot-relative (BeyondMimic torso-aligned) reference window with stride 5, left-leg-vs-right-leg self-collision, no
reference skip, bf16. `supergpc_tracker` = `blinkmimic` + the same + super-gpc's settings (policy batch 4096, 10
world-model batches of a 2048 x 3 world model, probe tiles of 300 frames with lead 200-450, no mirror augmentation,
6000 iterations), bf16.

### 2026-11-28: setup measurements

- **Self-collision rule.** With every robot collision geom colliding, 17.5 % of the LAFAN1 reference frames (every 3rd
  source frame, 88,250 frames) self-penetrate, up to 74 mm, almost all arms against the torso, pelvis and hips: the
  G1's collision geoms are mesh convex hulls, bloated around the torso, and the retargets ignore collision. Limbs vs
  limbs: 1.53 % (hands vs thighs). Left leg vs right leg only: 0.25 % (mostly knee vs knee). Adopted: legs only. Worked.
- **Smoke run** (`gpc_tracker`, seed 0, 200 iterations, bf16): stable (finite losses), 0.84-0.88 it/s before the probe
  sweeps (the `macmimic` humanoid: 1.30-1.36): ~35 % slower per iteration (per-step goal features with FK in
  imagination, no hoisted encodings, self-collision). Code use: `tok_ppl` 68 -> 135, distinct codes 66 % -> 92 %,
  `extreme_frac` 0.52 -> 0.76 (codes at +-3; uniform would be 2/7: watch it, saturated tanh starves the
  straight-through gradient).
- **Reference, first attempt (stopped):** the automatic precision picked fp32 (start-up benchmark 6.18 vs 5.81 TFLOPS,
  ratio 0.94 < 0.95) and ran at 0.07 it/s (14 s per iteration: world model 5.8 s, policy 7.2 s). Both GPC presets now
  pin bf16 (super-gpc's autocast); restarted.
- **Reference, bf16** (`logs/gpc/ref_s0`, started 10:35): 0.14 it/s at it 50 (world model 3.0 s, policy 3.6 s per
  iteration), twice the fp32 attempt. At it 1000 (2.21 h): training return 0.608, normalized episode return 0.59,
  0.07 of episodes ending in failure; `tok_ppl` 1280, distinct codes 99 %, `extreme_frac` 0.33 (down from 0.52 at
  it 200), all 7 levels used. The `macmimic` humanoid had the same normalized episode return near it 700 (0.2 h) and
  reached 0.72 at it 1400, when its evaluation crossed 0.82: at this pace the reference needs several more hours.
  From 12:54 the Stage 2 implementation shares the Mac (unit tests only); its windows are in the Stage 2 ledger and
  the reference's speed inside and outside them will be compared.
- **Reference at it 1500** (3.50 h): training return flat since it 800 (0.59-0.61; normalized episode return
  0.55 -> 0.59). Evaluation of `ckpt_001500` (40 clips, 2 threads, 2.9 min next to the run): normalized return
  **0.573**, 1 failed clip (dance1_subject1); `tok_ppl` 1854 of 2401 (per token 1745-1980), distinct codes 89 %,
  `extreme_frac` 0.29, all 7 levels used. The strict target (0.82) is far: the `macmimic` humanoid evaluated 0.73 at
  its it 800 (0.23 h). If the reference ends its 6000 iterations below 0.82, the Stage 1 bar becomes the reference's
  best evaluated checkpoint (the design's second condition) and the strict target is reported separately.
- Iteration speed next to the Stage 2 implementation's tests and the user's other workloads: 0.06-0.16 it/s
  (world model 2.9-11.0 s per iteration against ~3.0 s quiet).

### Hypotheses for the hill-climb (to test after the reference)

1. `torso_pose` computes FK of all 14 tracked bodies to read the torso: only pelvis -> waist -> torso is needed (cheap).
2. Goal stride 1 (MacMimic's) vs 5 (super-gpc's) for the window: speed vs code quality.
3. The macmimic systems levers carry over (overlap, batch schedule, focus replay); the extra per-step goal cost moves
   the learner/actor balance, so the policy batch may need re-tuning.
4. Saturated codes (`extreme_frac`): a smaller pre-tanh scale or an entropy term, if code use limits the prior later.

## BONES-SEED licence (read 2026-11-28, LICENSE.md of `bones-studio/seed`)

What it means for this project (the licence text is public; nothing from the dataset is quoted here):
- Licensees are an Academic User (non-profit institution, non-commercial research made public) or a Qualifying
  Startup (a commercial entity under USD 1M annual revenue); no one else has rights.
- Allowed: processing the data in memory to train and evaluate models ("Results"); robot control policies and
  motion-tracking models with non-data outputs are named as allowed. Not allowed: redistributing any portion of the
  data, public mirrors, re-identification, or generative models whose purpose is producing motion data.
- The data, its metadata, taxonomy and descriptions are confidential: no clip names, clip lists, category names or
  per-category tables leave this Mac; public numbers are aggregates (hours, clip counts, metrics). No test fixture
  from real files: tests synthesize the format.
- Attribution is required for any public display of results: "Motion Data by Bones Studio" (https://bones.studio/);
  for distributed models or software, "Training data includes Motion Data by Bones Studio" plus "Use of the
  underlying dataset is subject to the BONES Motion Capture Dataset License Agreement." Any page or README section
  with BONES-SEED-derived numbers carries it.
- Download needs this Mac logged in to Hugging Face with the account that accepted the licence (the archive is
  refused without it; LICENSE.md itself is public).
