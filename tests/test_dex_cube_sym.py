"""The world model's cube-symmetry augmentation (`--wm_cube_sym`): the cube is a single box with equal sides, isotropic
inertia and one friction, and every input but its orientation is in the palm frame, so relabeling its body axes by any
of its 24 rotations (R -> R S) maps a transition to another one of the same physics (up to the hidden +-3 mm centre of
mass offset). Training windows draw S per window; the termination head's features keep the episode's labeling."""

import mlx.core as mx
import numpy as np

from supermimic_mlx.dex.buffer import DexReplay
from supermimic_mlx.dex.learner import Learner, LearnerCfg, cube_rotations, relabel_cube
from supermimic_mlx.dex.mdp import difference, so3_exp
from supermimic_mlx.dex.sim import DexEnv
from supermimic_mlx.dex.train import fields


def test_the_24_cube_rotations_form_a_group():
    G = cube_rotations()
    assert G.shape == (24, 3, 3)
    np.testing.assert_allclose(np.linalg.det(G), 1.0)
    keys = {g.round().astype(int).tobytes() for g in G}
    assert len(keys) == 24
    for a in G[::5]:
        for b in G[::7]:
            assert (a @ b).round().astype(int).tobytes() in keys


def test_relabeling_rotates_only_the_body_frame_rotation_delta():
    rng = np.random.default_rng(0)
    B = 6
    x = rng.normal(size=(B, 58)).astype(np.float32)
    R = np.array(so3_exp(mx.array(rng.normal(size=(B, 3)).astype(np.float32))))
    R1 = R @ np.array(so3_exp(mx.array(0.1 * rng.normal(size=(B, 3)).astype(np.float32))))
    x1 = x + 0.05 * rng.normal(size=(B, 58)).astype(np.float32)
    x[:, 43:52], x1[:, 43:52] = R.reshape(B, 9), R1.reshape(B, 9)
    S = cube_rotations()[rng.integers(0, 24, B)]
    d = np.array(difference(mx.array(x), mx.array(x1)))
    dS = np.array(difference(relabel_cube(mx.array(x), mx.array(S)), relabel_cube(mx.array(x1), mx.array(S))))
    keep = np.r_[0:46, 46:52]
    keep = keep[(keep < 43) | (keep >= 46)]
    np.testing.assert_allclose(dS[:, keep], d[:, keep], atol=1e-5)  # joints, cube position and velocities
    np.testing.assert_allclose(dS[:, 43:46], np.einsum("bji,bj->bi", S, d[:, 43:46]), atol=1e-4)  # S^T increment
    back = relabel_cube(relabel_cube(mx.array(x), mx.array(S)), mx.array(np.swapaxes(S, 1, 2)))
    np.testing.assert_allclose(np.array(back), x, atol=1e-6)


def _learner_and_window(N=8):
    env = DexEnv(N, seed=5)
    buf = DexReplay(8, N, fields(N), seed=5)
    L = Learner(env.task, env.xi.shape[1], LearnerCfg(wm_hidden=(16, 16, 16), horizon=4), seed=0)
    for i in range(6):
        rec, _ = env.step(mx.random.uniform(-1, 1, (N, 20), key=mx.random.key(i)))
        buf.add(rec)
        a = {k: mx.array(rec[k]) for k in ("x", "x1", "u", "m", "aux", "action", "c", "contact")}
        L.update_norms(a["x"], a["x1"], a["u"], a["m"], a["aux"], a["action"], a["c"], a["contact"], mx.array(env.xi))
    keys = ["x", "x1", "push", "u", "c", "action", "m", "aux", "contact", "terminated"]
    s = buf.sample(16, 3, keys=keys, rng=np.random.default_rng(1))
    w = {k: mx.array(v) for k, v in s.items() if k != "env"}
    w["xi"], w["terminated"] = mx.array(env.xi[s["env"]]), w["terminated"].astype(mx.float32)
    return L, w


def test_the_identity_relabeling_leaves_the_world_model_loss_unchanged():
    L, w = _learner_and_window()
    L.cfg.wm_window = 3
    base, (pf, tf) = L._wm_loss(w, None)
    wi = dict(w, sym=mx.array(np.broadcast_to(np.eye(3, dtype=np.float32), (16, 3, 3))))
    same, (pf2, tf2) = L._wm_loss(wi, None)
    np.testing.assert_allclose(float(same), float(base), rtol=1e-5)
    np.testing.assert_allclose(np.array(pf2), np.array(pf), atol=1e-5)
    np.testing.assert_allclose(np.array(tf2), np.array(tf), atol=1e-5)


def test_a_relabeled_window_keeps_the_head_features_in_the_episode_labeling():
    """The termination head's true features come from the recorded states, untouched; its predicted features undo the
    relabeling, so a world model that is exactly equivariant gives the same features under any S."""
    L, w = _learner_and_window()
    L.cfg.wm_window = 3
    S = cube_rotations()[np.random.default_rng(2).integers(0, 24, 16)]
    _, (_, tf) = L._wm_loss(w, None)
    loss, (pf2, tf2) = L._wm_loss(dict(w, sym=mx.array(S)), None)
    assert np.isfinite(float(loss))
    np.testing.assert_allclose(np.array(tf2), np.array(tf), atol=1e-5)
    assert pf2.shape == tf2.shape
