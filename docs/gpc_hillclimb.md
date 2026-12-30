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
- **Reference at it 2000** (5.01 h): training return 0.637, normalized episode return 0.61. Evaluation of
  `ckpt_002000`: normalized return **0.599**, no failed clip, `tok_ppl` 1921, `extreme_frac` 0.26. +0.026 per 500
  iterations since it 1500: a straight line would reach ~0.80 by it 6000, so the strict 0.82 looks out of reach of
  this budget.
- **Reference final** (6000 iterations, 14.74 h, finished 2026-11-29 01:24; all 60 checkpoints evaluated afterwards,
  4 at a time, `--keep_all_ckpts`, in `logs/gpc/ref_s0/eval.csv`):

  | it | train h | norm return | failed | `tok_ppl` | `extreme_frac` |
  |---|---|---|---|---|---|
  | 500 | 1.11 | 0.362 | 16 | 902 | 0.45 |
  | 1000 | 2.21 | 0.485 | 11 | 1633 | 0.32 |
  | 2000 | 5.01 | 0.599 | 0 | 1921 | 0.26 |
  | 3000 | 7.70 | 0.606 | 0 | 1925 | 0.24 |
  | 4000 | 10.15 | 0.619 | 1 | 1930 | 0.24 |
  | 5000 | 12.90 | 0.603 | 0 | 1977 | 0.25 |
  | **5800** | **14.38** | **0.634** | **0** | 1978 | 0.25 |
  | 6000 | 14.74 | 0.620 | 0 | 1978 | 0.25 |

  A plateau from it 2000 on (0.60-0.63; neighbouring checkpoints differ by up to 0.016). The reference does not
  clear the tracker floor (0.82, no failed clip), so, as ruled above, **the Stage 1 bar is its best evaluated
  checkpoint: normalized return 0.634 with no failed clip, first reached at it 5800 (14.38 h raw)**. At its quiet
  pace (6.54 s per iteration, the 10th percentile of its 50-iteration windows, which include the probe sweeps) it
  5800 takes **10.5 h**; the difference is the Mac's other workloads. First crossings with no failed clip: 0.60 at
  it 2100 (5.44 h), 0.62 at it 3200 (8.15 h). The spec's gate still applies: Stage 2 trains only on a tracker that
  reaches 0.82. Token perplexity for the 80 % code-richness rule: 1978 at it 5800 (80 % = 1582).
- Iteration speed next to the Stage 2 implementation's tests and the user's other workloads: 0.06-0.16 it/s
  (world model 2.9-11.0 s per iteration against ~3.0 s quiet). The same dips (0.06 it/s, world model 10.5 s at it
  1900) also occur with none of our work running: the Mac's other workloads cause them too.

### 2026-11-29: `gpc_tracker` (the `macmimic` recipe)

- **Seed 0, 2000 iterations** (`logs/gpc/gt_s0`, solo apart from the user's workloads, load average 20-28): 0.886 h,
  0.48-0.71 it/s (4.2x the reference per iteration). Evaluation: 0.338 at it 300 (6.7 min), 0.509 at it 1000
  (25.7 min), best **0.565 at it 1900 (50.0 min), 1 failed clip**; from it 1000 on 1-5 failed clips per checkpoint
  (fallAndGetUp, fight, jumps), never 0. `tok_ppl` 1563 at it 2000: just under the 80 % rule (1582). Per hour far
  ahead of the reference (0.31 with 15 failed at its 53 min), but it plateaus lower: 0.53-0.56 after it 1300.
- The policy step-size decay hit its deadline at it 800 (`--lr_decay_by 800` from `macmimic`, training return 0.48);
  the reference's (super-gpc's own rule: trigger 0.75, deadline 1400) came at it 1400. The macmimic deadline was set
  for a tracker that reaches 0.75 by then; the GPC tracker does not.
- Next: **H1** `--lr_decay_by 1400 --iterations 3000` (the reference's deadline). Then, if the plateau stays, the
  per-iteration learning gap: the reference's training return was 0.608 at it 1000 against 0.510 here (policy batch
  4096 vs 1280, 10 vs 3 world-model updates of a 2048- vs 1024-wide model): **H2** policy batch 2560, **H3** policy
  EMA 0.995 (the reference's, for the oscillating failed clips).
- **H1 `--lr_decay_by 1400 --iterations 3000`** (`logs/gpc/gt_h1_s0`, solo): 1.286 h, training return 0.608 at
  it 3000 (seed 0 baseline: 0.578 at it 2000). Evaluation: best **0.568 at it 2400 (61.4 min), 1 failed**; 0.55-0.57
  with 1-4 failed clips from it 2400 to 3000. `tok_ppl` 1626 (passes the 80 % rule). **Did not work** for the
  evaluated return (a tie with the baseline's 0.565) though training return rose; kept (codes richer, no cost).
- World model, reference vs `gpc_tracker` at it 3000: loss 0.086 vs 0.168, imagined return 0.744 vs 0.690 (2048- vs
  1024-wide, 10 vs 3 updates per iteration at 1x vs 8x step size, no mirror vs 0.5 mirror; the mirror only touches
  state, actions and contact inputs, so it is consistent with the robot-relative goal window).
- Next, side by side (untimed, judged per iteration; the winner is re-timed solo): **H2** H1 + 2048-wide world
  model (`logs/gpc/gt_h2_s0`); **H3** H1 + policy EMA 0.995 (`logs/gpc/gt_h3_s0`).

- **H5 on-policy distillation** (`src/supermimic_mlx/gpc/distill.py`, commits ee87a03 + 9fdc953, reviewed;
  `logs/gpc/dist_s0`, untimed next to H2/H3): teacher `logs/hill/MM1_s2/ckpt_002000` (`macmimic`, 0.842, 35.0 min),
  4096 worlds x 8 steps per iteration, replay 524,288 samples, 8 Adam updates of 4096 per iteration (lr 3e-4), teacher
  share from 1 to 0 over iterations 0-100 (actual: student-only from it ~160), 1500 iterations (0.70 h on top of the
  teacher's 0.58 h). Action MSE 1.35 -> 0.45 at it 100 -> 0.39 at it 1500, still falling slowly; student-driven
  training episodes ending in a fall 41 % (it 200) -> 24 % (it 1500); `tok_ppl` (train log) 1510. Evaluation (every
  5th checkpoint): 0.035 at it 300, 0.119 at it 550, **0.171 at it 1300 (1.19 h with the teacher), 38/40 clips
  failed**. **Did not work**: far below RL (0.565 with 1 failed at 0.83 h). Likely cause: the teacher's action adds
  the reference joint angles through its reference skip, which the student must carry through 16 codes of 7 levels;
  regression gives the average action where the code cannot say which, and averaged actions do not balance. RL finds
  a policy that works within the bottleneck instead. Not pursued further now; variants parked: the distillation loss
  as a decaying auxiliary term inside RL (as ∇Mimic regresses onto action targets), or a teacher without the skip.
- Memory incident (12:00): H2 + H3 + the distillation (3.3 GB replay) pushed the Mac into 13 GB of swap; H2 and H3
  stalled in page-ins for ~50 min (numpy indexing of paged-out replay) and then thrashed against each other. H2 was
  stopped at it 400 (to resume from `ckpt_000400`); H3 recovered. Rule: at most two GPC trainings at once on this Mac,
  none next to a distillation run.
- **H3 H1 + `--pi_ema 0.995`** (`logs/gpc/gt_h3_s0`; shared the Mac with H2, the distillation and Stage 2, so its
  4.19 h is not a timing; solo, 3000 iterations take ~1.3 h as H1): first checkpoints with no failed clip (it 2200:
  0.571; 2300, 2400, 2700, 2800), **best with none failed 0.582 at it 2800**, 0.588 at it 2900 with 2 failed.
  `tok_ppl` 1687 (passes). Training return 0.612 at it 3000. **Worked, modestly** (+0.015 and clean checkpoints);
  kept. Still below the bar (0.634) and rising ~0.01 per 500 iterations.
- **H2 H1 + 2048-wide world model** (`logs/gpc/gt_h2_s0`, restarted; shared with Stage 2, 5.92 h, not a timing):
  best with none failed **0.569 at it 2600**; `tok_ppl` 1168 (**fails** the 80 % rule); world-model loss at it 3000
  0.208 vs H3's 0.133 (the 8x world-model step size was tuned for the 1024-wide model). **Did not work**: no return
  gain, poorer codes, +cost. Rejected.
- Per iteration the GPC tracker trails the reference by ~0.025-0.03 from it 1000 on (ref 0.485 / 0.599 / 0.606 at
  it 1000 / 2000 / 3000, H3 0.476 / 0.572 / 0.579). Next: **H4** H3 + policy batch 2560 (the reference uses 4096;
  policy-gradient variance is the likeliest per-iteration gap), `logs/gpc/gt_h4_s0`, shared with Stage 2.
- H2 was restarted from scratch at 17:05 (a stopped run keeps no resumable state; the stalled copy is in the
  scratchpad's `aborted/`).
- **Ruling (Stage 2 teacher):** no GPC tracker reaches the spec's 0.82 gate (the reference ends at 0.634, our RL
  variants at ~0.57). Stage 2's reference and hill-climb use the Stage 1 reference's best checkpoint
  (`logs/gpc/ref_s0/ckpt_005800`: 0.634, no failed clip, `tok_ppl` 1978), the same teacher for both, so their
  comparison is fair; the 0.82 gate is deferred until a GPC tracker reaches it, and the Stage 2 numbers are re-measured
  on that tracker then. Cost if wrong: one more Stage 2 reference run.

### Hypotheses for the hill-climb (to test after the reference)

1. `torso_pose` computes FK of all 14 tracked bodies to read the torso: only pelvis -> waist -> torso is needed (cheap).
2. Goal stride 1 (MacMimic's) vs 5 (super-gpc's) for the window: speed vs code quality.
3. The macmimic systems levers carry over (overlap, batch schedule, focus replay); the extra per-step goal cost moves
   the learner/actor balance, so the policy batch may need re-tuning.
4. Saturated codes (`extreme_frac`): a smaller pre-tanh scale or an entropy term, if code use limits the prior later.
5. On-policy distillation instead of RL from scratch (added 2026-11-28, from a note on distilling a privileged teacher
   into a student on the student's own samples). The `macmimic` humanoid tracker reaches 0.82 in 21.6 min on the same
   simulator and action space. It becomes the teacher: the GPC student (FSQ encoder + proprio-only decoder) drives the
   robot, and the loss regresses its action onto the teacher's action in the states the student visits (DAgger, as
   PULSE distils PHC into a latent space). The teacher sees the reference, as the student's encoder does. Neither
   super-gpc nor our port does this: both train Stage 1 by RL alone. The time to the bar includes the teacher's
   21.6 min. Risks: the student's ceiling is the teacher's; the codes may be a worse vocabulary for the prior, so judge
   `tok_ppl`, `extreme_frac` and Stage 2 quality as well as tracking; an RL fine-tune may be needed to close the gap.

## Stage 2: the prior

### 2026-11-29: the `supergpc_prior` reference (`logs/gpc_prior/ref_s1`)

- Seed 1, teacher `logs/gpc/ref_s0/ckpt_005800` (ruling above), `--ckpt_every 250`, 6000 iterations; shares the Mac
  with Stage 1 runs (Stage 2 collects, then trains, so its progress per iteration does not depend on load; its time
  is iterations to the bar x its solo seconds per iteration). 0.04-0.06 it/s shared; the smoke run measured 17.5 s
  per iteration under the user's load.
- Quality protocol at it 1000 (5.55 h shared): free/upright/full survival **0.967**, push 2.4 m/s fall-or-stuck
  **0.035**: **passes the bar** (>= 0.90, <= 0.10). Held-out cross-entropy 5.11 vs 1.08 on training clips. Motion
  spread is small: free 10 s pose APD 0.079 m, root APD 0.24 m. One quality evaluation takes ~15 min (6 threads,
  shared).
- Earlier checkpoints pass too (quality, shared wall time): it 250 (1.50 h) survival 0.910, fall-or-stuck 0.098;
  it 500 (2.90 h) 0.957 / 0.088; it 750 (4.08 h) 0.979 / 0.051; it 1000 0.967 / 0.035. Pose APD falls as it trains
  (0.147, 0.102, 0.074, 0.079 m) and the held-out / training cross-entropy gap widens (4.24 / 2.00 at it 250, 5.11 /
  1.08 at it 1000): the prior grows more conservative as it fits the training clips.
- Quality, continued: it 1250 0.961 / 0.043; it 1500 0.922 / 0.057; it 1750 0.947 / 0.045. Best so far by survival
  minus fall-or-stuck: it 1000 (0.932); a plateau with sampling noise from it 750 on.
- **Ruling (Stage 2 bar), as for Stage 1:** the floor alone is cleared by the reference's first checkpoint, so it
  cannot measure speed. The Stage 2 bar is the reference's best evaluated checkpoint over its run, chosen by the
  largest survival minus fall-or-stuck rate; a run reaches the bar at its first checkpoint with survival >= and
  fall-or-stuck <= that checkpoint's values. The reference's time is the training time of that checkpoint. Its
  checkpoints are scored as they are written (`evaluate_prior --watch`). Cost if wrong: the bar is set by a
  best-of-N pick (sampling error ~0.008 per rate), as Stage 1's was.
- **Ruling (Stage 2 guard):** the bar measures only staying up, which a prior that mostly stands passes. A faster
  prior is accepted only if its free 10 s pose APD is at least 80 % of the reference's at the reference's first
  passing checkpoint (as Stage 1's code-richness rule guards against collapsed codes). Cost if wrong: a fast prior
  rejected for a diversity it never needed.

### Hypotheses (to test after the `supergpc_prior` reference)

1. Prior-driven collection (DAgger). Super-gpc's Stage 2, like ours, learns only from rollouts the teacher drives, so
   the prior never sees its own drift. Its evaluation already labels prior-driven states with the teacher's codes
   (`code_match_teacher` in super-gpc's `stage2.py`), but only as a metric. Proposal: a share β of the worlds is
   driven by the prior (nucleus-sampled codes into the frozen decoder), labelled by the teacher's codes for the
   reference clip, β annealed from 0 upward. Target: the closed-loop bar (free survival, fall-or-stuck after a
   2.4 m/s push), which teacher forcing alone does not train. Risk (bias): once the prior's motion leaves the clip,
   the teacher's "return to the clip" label fights the prior's own continuation. Keep prior-driven stretches short
   and reset them to the clip.
2. Soft targets: a distribution over the 7 levels of each code from the teacher's pre-quantization values, in place
   of a one-hot label with 0.01 smoothing. Low priority: smaller than (1), and it changes the loss that the token
   perplexity is compared on.

Already covered, and not repeated: restarting from failure points is what the adaptive start bins do
(`--eprobe_resume` did not help the humanoid), and the world model's backpropagated return already gives a reward
per step rather than one per episode.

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
