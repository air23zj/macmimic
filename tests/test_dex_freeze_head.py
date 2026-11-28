"""--freeze_head (diagnostic): the termination head neither trains nor updates its input normalizer; the world model does."""

import os

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from supermimic_mlx.checkpoint import load_tree
from supermimic_mlx.dex import assets
from supermimic_mlx.dex.pen.clips import PEN_DIR
from tests.test_dex_norms import _window, learner, setup  # noqa: F401
from tests.test_dex_pen_train import TINY, _run

pytestmark = pytest.mark.skipif(  # the hand scene (the norms fixtures) and the pen clips (the runs)
    not (assets.WUJI_HAND2_DESCRIPTION_DIR / "mjcf" / "right.xml").exists()
    or not (PEN_DIR / "clips" / "03_continuous_multi_axis" / "index.json").exists(),
    reason="the Wuji hand assets or the pen-spin clips are missing: run tools/download_dex_assets.sh first",
)

NORM_IN = ("x", "x1", "u", "m", "aux", "action", "c", "contact")


def _head(L):
    return [np.array(v) for _, v in tree_flatten(L.fail.parameters())] + [np.array(x) for x in (L.fail.norm.mean, L.fail.norm.var, L.fail.norm.count)]


def _wm(L):
    n = (L.wm.norm, L.wm.delta_norm)
    return [np.array(v) for _, v in tree_flatten(L.wm.parameters())] + [np.array(x.mean) for x in n]


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def _drive(env, recs, freeze):
    L = learner(env)
    L.freeze_head = freeze
    norm = lambda r: L.update_norms(*(mx.array(r[k]) for k in NORM_IN), mx.array(env.xi))  # noqa: E731
    norm(recs[0])
    mx.eval(L.state)
    h0, w0 = _head(L), _wm(L)
    for r in recs[1:4]:
        norm(r)
        L.wm_update(_window(env, r), 1e-3)
    mx.eval(L.state)
    return h0, w0, _head(L), _wm(L)


def test_a_frozen_head_keeps_its_weights_and_normalizer_and_the_world_model_moves(setup):  # noqa: F811
    env, _, recs = setup
    h0, w0, h1, w1 = _drive(env, recs, True)
    assert _same(h0, h1)
    assert not any(np.array_equal(a, b) for a, b in zip(w0[-2:], w1[-2:]))  # both wm normalizers' means
    assert not all(np.array_equal(a, b) for a, b in zip(w0, w1))  # and the world model's weights


def test_without_the_freeze_the_head_trains(setup):  # noqa: F811
    env, _, recs = setup
    h0, _, h1, _ = _drive(env, recs, False)
    assert not _same(h0, h1)
    assert float(h1[-1]) > float(h0[-1])


def test_the_freeze_is_off_by_default(setup):  # noqa: F811
    assert learner(setup[0]).freeze_head is False


def test_a_frozen_run_keeps_the_head_it_started_with(tmp_path):
    base = str(tmp_path / "base")
    _run(base, "--preset", "pen_dexsupermimic", *TINY)
    d = str(tmp_path / "frozen")
    _run(d, "--preset", "pen_dexsupermimic", *TINY, "--init_from", os.path.join(base, "last"), "--init_parts", "fail", "--freeze_head")
    t0, t1 = load_tree(os.path.join(base, "last")), load_tree(os.path.join(d, "last"))
    assert set(t0["fail"]) == set(t1["fail"])
    for k in t0["fail"]:  # weights and the normalizer's mean / var / count
        np.testing.assert_array_equal(np.asarray(t0["fail"][k]), np.asarray(t1["fail"][k]), err_msg=k)
    assert any(float(np.asarray(t1["wm"][k])) > 0 for k in t1["wm"] if k.endswith("count"))  # the world model's normalizers ran
    assert float(np.asarray(t1["fail"]["norm.count"])) == float(np.asarray(t0["fail"]["norm.count"])) > 0
