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
