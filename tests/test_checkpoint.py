"""Checkpoint pruning: keep the newest, the best evaluated and every not yet evaluated checkpoint's weights."""

import os

import mlx.core as mx

from supermimic_mlx.checkpoint import checkpoint_paths, load_tree, prune_checkpoints, save_tree

HEADER = "iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n"


def _run(tmp_path, iters, evals):
    for it in iters:
        save_tree(str(tmp_path / f"ckpt_{it:06d}"), {"pi": {"w": mx.full((2,), float(it))}, "meta": {"iteration": it}})
    with open(tmp_path / "eval.csv", "w") as f:
        f.write(HEADER)
        for it, (ret, failed) in evals.items():
            f.write(f"{it},0.1,x,y,{ret},{ret},{failed},\n")


def _weights(tmp_path):
    return sorted(int(p[5:11]) for p in os.listdir(tmp_path) if p.endswith(".safetensors") and ".tmp." not in p)


def test_keeps_newest_best_and_unevaluated(tmp_path):
    # 400 is the strict best (0 failed beats a higher return with 1 failed), 200 the best by return alone (what
    # tools/hillclimb.sh reports); 600 is not evaluated yet; 700 is the newest
    _run(tmp_path, [100, 200, 300, 400, 500, 600, 700], {100: (0.5, 3), 200: (0.9, 1), 300: (0.7, 0), 400: (0.8, 0), 500: (0.6, 2)})
    deleted = prune_checkpoints(str(tmp_path))
    assert _weights(tmp_path) == [200, 400, 600, 700]
    assert sorted(int(os.path.basename(p)[5:11]) for p in deleted) == [100, 300, 500]
    assert sorted(p for p in os.listdir(tmp_path) if p.endswith(".json")) == [f"ckpt_{it:06d}.json" for it in range(100, 800, 100)]
    assert float(load_tree(str(tmp_path / "ckpt_000400"))["pi"]["w"][0]) == 400.0


def test_hand_tasks_keep_only_the_best_by_return(tmp_path):
    # the hand trainer: "return" is goals, "failed" drops; the idle 100 (no goals, no drops) is not kept
    _run(tmp_path, [100, 200, 300, 400], {100: (0.0, 0), 200: (6.2, 3), 300: (4.5, 1), 400: (5.0, 2)})
    prune_checkpoints(str(tmp_path), strict_best=False)
    assert _weights(tmp_path) == [200, 400]


def test_tie_keeps_later_and_nothing_evaluated_keeps_all(tmp_path):
    _run(tmp_path, [100, 200, 300], {100: (0.8, 0), 200: (0.8, 0)})
    prune_checkpoints(str(tmp_path))
    assert _weights(tmp_path) == [200, 300]
    other = tmp_path / "fresh"
    other.mkdir()
    _run(other, [100, 200, 300], {})
    assert prune_checkpoints(str(other)) == []
    assert _weights(other) == [100, 200, 300]


def test_ignores_partial_rows_and_temp_files(tmp_path):
    _run(tmp_path, [100, 200, 300], {100: (0.9, 0), 200: (0.5, 0)})
    with open(tmp_path / "eval.csv", "a") as f:
        f.write("300,0.1")  # a row being appended
    (tmp_path / "ckpt_000400.tmp.safetensors").write_bytes(b"")
    prune_checkpoints(str(tmp_path))
    assert _weights(tmp_path) == [100, 300]  # 300: newest and not (fully) evaluated; 200 pruned
    assert (tmp_path / "ckpt_000400.tmp.safetensors").exists()


def test_checkpoint_paths_skip_writes_in_progress(tmp_path):
    _run(tmp_path, [100], {})
    (tmp_path / "ckpt_000200.tmp.safetensors").write_bytes(b"")
    assert [os.path.basename(p) for p in checkpoint_paths(str(tmp_path))] == ["ckpt_000100.safetensors"]


def test_evaluator_prunes_only_on_the_standard_evaluation():
    from types import SimpleNamespace

    from supermimic_mlx.evaluate import _prunes

    std = dict(keep_all_ckpts=False, every=1, out="eval.csv", clips=None, sim_backend="mujoco")
    assert _prunes(SimpleNamespace(**std))
    for k, v in (("keep_all_ckpts", True), ("every", 2), ("out", "eval_sdx.csv"), ("clips", "walk1_subject1"), ("sim_backend", "superdex")):
        assert not _prunes(SimpleNamespace(**dict(std, **{k: v}))), k
