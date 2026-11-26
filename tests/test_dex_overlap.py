"""--overlap (actor | learner): the collection acts with a snapshot of the actor and defers the world-model and
termination-head normalizer updates until the learner job is done. After a short run every normalizer must have seen
exactly the rows the sequential loop feeds it (a lost or doubled handoff shows up as a different count).

Each run is a subprocess: the trainer sets process-wide MLX precision switches."""

import os
import subprocess
import sys

import numpy as np

from supermimic_mlx.checkpoint import load_tree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = ["--preset", "macmimic", "--precision", "fp32", "--num_envs", "64", "--iterations", "6", "--warmup_steps", "16",
        "--wm_hidden", "64,64", "--wm_batch", "64", "--pi_batch", "64", "--horizon", "4", "--critic_epochs", "1",
        "--critic_minibatches", "2", "--failure_warmup_iters", "2", "--eval_envs", "8", "--eval_steps", "20",
        "--log_every", "100", "--ckpt_every", "100"]  # fmt: skip


def _counts(log_dir: str, mode: str) -> dict:
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    subprocess.run([sys.executable, "-m", "supermimic_mlx.dex.train", *TINY, "--log_dir", log_dir, mode], check=True, env=env,
                   cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    t = load_tree(os.path.join(log_dir, "last"))
    return {f"{m}.{k}": float(np.asarray(v)) for m in ("pi", "wm", "fail") for k, v in t[m].items() if k.endswith("count")}


def test_overlap_feeds_every_normalizer_the_same_rows(tmp_path):
    seq = _counts(str(tmp_path / "seq"), "--no-overlap")
    ov = _counts(str(tmp_path / "ov"), "--overlap")
    steps = 16 + 2 + 3 + 2 + 3 + 2 + 3  # the warm-up, then 2.5 simulator steps per iteration (--utd 0.4)
    assert seq["pi.norm.count"] == steps * 64  # the actor's normalizer sees every world
    assert ov == seq


def test_pi_ema_checkpoints_the_average(tmp_path):
    """--pi_ema: checkpoints hold the averaged actor (its normalizer is the live actor's), last.* also the live one."""
    d = str(tmp_path / "ema")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    subprocess.run([sys.executable, "-m", "supermimic_mlx.dex.train", *TINY, "--log_dir", d, "--overlap", "--pi_ema", "0.5"],
                   check=True, env=env, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    last, ckpt = load_tree(os.path.join(d, "last")), load_tree(os.path.join(d, "ckpt_000006"))
    pi, live = last["pi"], last["pi_live"]
    assert set(pi) == set(live)
    for k in pi:
        if k.startswith("norm."):
            np.testing.assert_array_equal(np.asarray(pi[k]), np.asarray(live[k]))
        np.testing.assert_array_equal(np.asarray(pi[k]), np.asarray(ckpt["pi"][k]))
    assert any(not np.array_equal(np.asarray(pi[k]), np.asarray(live[k])) for k in pi if not k.startswith("norm."))
