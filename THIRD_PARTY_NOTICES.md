# Third-party notices

This port is derived from BlinkMimic (https://github.com/fuyichen0725/blinkmimic), MIT License:

```
MIT License

Copyright (c) 2026 Fuyi Chen
Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which this software is derived)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

BlinkMimic's own notices follow.

## Third-party notices

Portions of `src/blinkmimic/` and `tools/` come from [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)
(Chong Zhang) and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao), used under their MIT
Licenses, reproduced below.

## InstantTrack

```
MIT License

Copyright (c) 2026 Huy-Quang-Dao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## supermimic_vibed

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Wuji hand tasks (src/supermimic_mlx/dex/)

`assets.py`, `scene.py`, `mdp.py` and `events.py` port task definitions from Wuji Technology's
[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) (commit 5fcc711, Apache-2.0) and follow the scene
assembly and event semantics of [mjlab](https://github.com/mujocolab/mjlab) 1.6.0 (Apache-2.0, Copyright 2025, The
mjlab Developers). Those files carry the Apache-2.0 license (SPDX header) and state their modifications. wuji-mjlab's
NOTICE, as Apache-2.0 section 4(d) requires:

```
Wuji Hand RL Training Framework
Copyright 2026 Wuji Technology Co., Ltd.

This product includes software developed by:

- rsl-rl (BSD-3-Clause)
  Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
  https://github.com/leggedrobotics/rsl_rl

- mjlab (Apache-2.0)
  https://github.com/mujocolab/mjlab

- mujoco-warp (Apache-2.0)
  https://github.com/google-deepmind/mujoco_warp

- PyTorch (BSD-3-Clause)
  https://pytorch.org

- pupil-apriltags (BSD-2-Clause, dynamically linked, used in deploy/)
  https://github.com/pupil-labs/apriltags
  Copyright (c) 2013-2015, The Regents of The University of Michigan
  Copyright (c) 2015-2018, Matt Zucker
```

The training code of the hand tasks (`dex/learner.py`, `networks.py`, `buffer.py`, `sim.py`, `train.py`, `evaluate.py`,
`kinematics.py`, and `dex/pen/learner.py` and `dex/pen/evaluate.py`) is this repository's own (MIT), written from the method documented by
[Dex-Supermimic](https://github.com/CumulusAlpha/Dex-Supermimic); no code of Dex-Supermimic is included (its
repository carries no license). The Wuji Hand models ([wuji-description](https://github.com/wuji-technology/wuji-description),
MIT, Copyright (c) 2025 Wuji Technology) and Wuji's cube, pen and jig assets (Apache-2.0) are downloaded by
`tools/download_dex_assets.sh` and are not redistributed here.

### Pen spin (src/supermimic_mlx/dex/pen/)

`clips.py`, `camera.py`, `task.py` and `events.py` port the pen-spin task of wuji-mjlab (commit 5fcc711, Apache-2.0,
Copyright 2026 Wuji Technology Co., Ltd.; NOTICE above), and `sim.py` there is this repository's environment around that
task, which carries the same Apache-2.0 header and states its modifications (`pen/learner.py` and `pen/evaluate.py` are
this repository's own, MIT). Wuji's pen-spin clips (the retargeted pen trajectories, from the
`pen_spin/data/rawdata/clips/` folder of the wuji-mjlab release v2026.10.22 asset zip) ship with no license text. They
are downloaded and sha256-verified by `tools/download_dex_assets.sh`, and are neither committed nor redistributed here.
`docs/assets/pen.mp4` and `docs/assets/pen_poster.jpg` show a policy trained on them following one of the clips (the
translucent reference pen), which is a rendering of the clip's pen motion. Dex-Supermimic's pen method is followed
from its documentation only; none of its code is included. Dex-Supermimic's released checkpoints, used for local
checks (`tools/convert_dex_checkpoint.py`), are not redistributed either.

## super-gpc (src/supermimic_mlx/gpc/, motion.py, sim.py, mdp.py, FSQ policy in networks.py)

`gpc/tokens.py`, the Stage 2 files `gpc/prior.py`, `gpc/stage2.py`, `gpc/quality.py` and `gpc/evaluate_prior.py`,
`fsq` and the FSQ option of `Policy` in `networks.py`, `MotionLib.goal_aligned` and `MotionLib.split` in
`motion.py`, the Stage 2 additions to `sim.py` (pushes, uniform bins on a clip subset, reward-free stepping), and the
proprioception-only observation and `MDP.goal` in `mdp.py` port parts of
[super-gpc](https://github.com/DollhouseRobotics/super-gpc) (Dollhouse Robotics, commit b5639f0, Apache-2.0): the
finite-scalar-quantized tracker (`src/super_gpc/rl/networks.py`), the token packing and the code prior
(`src/super_gpc/rl/prior.py`), the code statistics, the Stage 2 trainer and its held-out evaluation
(`src/super_gpc/tasks/tracking/rl/stage2.py`, `stage2_cfg.py`), the closed-loop quality protocol and its metrics
(`src/super_gpc/tasks/tracking/rl/stage2_quality.py`, `src/super_gpc/scripts/evaluate_stage2_quality.py`), the
evaluation clip choice (`evaluation_clips` in `src/super_gpc/tasks/tracking/rl/stage1.py`), the robot-relative
reference window (`encoder_features` in `src/super_gpc/tasks/tracking/mdp/observations.py`) and the proprioceptive
observation (`actor_observation`, same file), and the list of removed clips (`docs/removed-shaking-motions.csv`) and the get-down AMP takes (`REFERENCE_CLIPS` in
`src/super_gpc/tasks/get_down/rl/get_down_cfg.py`), which name BONES-SEED clips and so are not vendored:
`tools/seed_gpc_lists.sh` downloads them at the pinned commit for `tools/seed_select.py`. The ported files say in their docstrings which source they follow and
what changed (torch to MLX, NumPy and MacMimic's CPU MuJoCo simulator). The repository's LICENSE is the unfilled
Apache-2.0 text and names no copyright holder (its README says "Apache License 2.0" and describes the code as Dollhouse
Robotics' training code), and it ships no NOTICE file, so there is no notice to reproduce under section 4(d).

## Dependencies and data

The Python dependencies (mjlab, MuJoCo, MuJoCo Warp, NVIDIA Warp, PyTorch, matplotlib, Pillow) are installed from
their own distributions under their own licenses (Apache-2.0, BSD-3-Clause and others) and are not redistributed here.
The LAFAN1 motions (Ubisoft La Forge, CC BY-NC-ND 4.0) and the Unitree G1 description (BSD-3-Clause) are downloaded
by `tools/download_data.sh` and are not redistributed here either; files derived from LAFAN1 (videos, GIFs,
checkpoints) are not covered by this repository's MIT License.
