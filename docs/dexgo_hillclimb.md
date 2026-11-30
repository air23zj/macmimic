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
- Full run: 222,456 candidates in 829 s (268 candidates/s, 12 workers; it ran next to an evaluation of another
  project).
- Yield: train pinch 0.17, wrap 0.27, side 0.27; test 0.16 / 0.23 / 0.26. Pinch yield falls with length (0.27 for
  10-15 cm, 0.13 for 25-32 cm) and with the CoM offset (0.19 near the centre, 0.13 beyond 16 % of the length).
- Type-change statistics (pinch / envelop pairs near the same end, within 3 cm along the axis), against the paper's
  ~90 deg mean object-to-hand rotation, ~30 deg mean finger change and > 70 deg maximum finger change:

  | split | pairs | rotation mean / max | finger change mean / max | nearest partner |
  |---|---|---|---|---|
  | train | 1,034,710 | 91.2 / 180.0 deg | 39.7 / 48.3 deg | 14.4 deg |
  | test | 342,260 | 91.3 / 180.0 deg | 40.8 / 48.2 deg | 15.5 deg |

  The gate (mean rotation >= 67 deg, mean finger change >= 22 deg) passes. The maximum finger change (48 deg) is below
  the paper's > 70 deg. The nearest partner is close, so the goal sampler draws a random same-end partner, not the
  nearest.
- Per-object counts: 17 of 123 training and 7 of 46 test objects have fewer than 8 pinch or 32 enveloping grasps,
  mostly too few enveloping grasps on short or bulged objects (fewest: 1 enveloping, 1 pinch); every object has at
  least one grasp of each type. All objects are kept; goals are drawn only where the object's library makes them
  feasible, and evaluation reports the (object, goal type) pairs it skips.
