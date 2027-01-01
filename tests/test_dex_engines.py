"""The other physics engines of the Hand 2 scene (docs/engine_ab.md) against MuJoCo. Each part is skipped where its engine
is not installed (superdex, mujoco-warp and newton live in environments of their own)."""

import numpy as np
import pytest

from supermimic_mlx.dex import scene as S

ENGINES = {"superdex": "superdex", "warp": "mujoco_warp", "kamino": "newton"}


def _batch(engine, m, n):
    pytest.importorskip(ENGINES[engine])
    if engine == "superdex":
        from supermimic_mlx.dex.sdx import HandSdxBatch

        return HandSdxBatch(m, n, nthread=1)
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    if engine == "warp":
        from supermimic_mlx.dex.warp import HandWarpBatch

        return HandWarpBatch(m, n)
    from supermimic_mlx.dex.kamino import HandKaminoBatch

    return HandKaminoBatch(m, n)


def _start(m, b, n):
    """Default pose, the cube 30 cm above the hand (free flight), every joint asked to move 0.1 rad."""
    from supermimic_mlx.dex.events import ReorientEvents, ReorientEventsCfg

    ev = ReorientEvents(m, b, n, np.random.default_rng(0), ReorientEventsCfg(max_common_steps=1), randomize=False)
    ev.reset(np.arange(n))
    b.bind("qpos")[:, -5] += 0.3
    b.bind("ctrl")[:] = ev.default_joint_pos + 0.1
    b.forward()


@pytest.mark.parametrize("engine", list(ENGINES))
def test_free_motion_matches_mujoco(engine):
    from mujoco.batch import Batch

    m = S.build_model(exact_com=True)
    b = _batch(engine, m, 2)
    ref = Batch(m, 2, nthread=1)
    try:
        for x in (ref, b):
            _start(m, x, 2)
        b.bind("qpos")[:], b.bind("qvel")[:] = ref.bind("qpos"), ref.bind("qvel")
        for x in (ref, b):
            x.step(nstep=10)
        q, q_ref = np.array(b.bind("qpos")), np.array(ref.bind("qpos"))
        assert np.abs(q - q_ref)[:, :-7].max() < 5e-3  # joints [rad]
        assert np.abs(q - q_ref)[:, -7:-4].max() < 1e-3  # falling cube [m]
    finally:
        if hasattr(b, "close"):
            b.close()


def test_warp_set_const_is_per_world():
    """Derived inertia fields must follow each world's own mass (they start sized for one world)."""
    m = S.build_model(exact_com=True)
    b = _batch("warp", m, 3)
    mass = b.expand("body_mass")
    mass[:] = np.asarray(m.body_mass)[None] * np.array([1.0, 1.5, 2.0])[:, None]
    b.set_const()
    total = b.m.body_subtreemass.numpy()[:, 0]
    np.testing.assert_allclose(total / total[0], [1.0, 1.5, 2.0], rtol=1e-4)
