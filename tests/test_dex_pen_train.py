"""The pen spin in the hand trainer (supermimic_mlx.dex.train --task hand2-pen-spin): a short run on tiny networks in
each preset's loop exits cleanly with a checkpoint and the pen's logs; the replay of upstream's 2,048 worlds fits in
memory. The preset and option parsing is tested in test_dex_presets.py (it needs no assets).

Each run is a subprocess: the trainer sets process-wide MLX precision switches."""

import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from supermimic_mlx.checkpoint import load_tree
from supermimic_mlx.dex.train import parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the policy from iteration 1, the termination head from 3 (1 + 2); critic minibatches from the tiny policy batch
TINY = ["--precision", "fp32", "--num_envs", "64", "--iterations", "6", "--warmup_steps", "16", "--wm_hidden", "64,64",
        "--wm_batch", "64", "--wm_batches", "2", "--pi_batch", "64", "--horizon", "4", "--critic_epochs", "1",
        "--critic_minibatches", "2", "--critic_rows", "0", "--wm_only_iters", "1", "--failure_warmup_iters", "2",
        "--eval_envs", "8", "--eval_steps", "20", "--log_every", "3", "--ckpt_every", "100", "--sim_threads", "4"]  # fmt: skip


def _run(log_dir: str, *argv: str) -> None:
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-m", "supermimic_mlx.dex.train", *argv, "--log_dir", log_dir], env=env, cwd=ROOT,
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]


@pytest.mark.parametrize("preset", ["pen_macmimic", "pen_dexsupermimic"])
def test_pen_smoke_run(tmp_path, preset):
    """64 worlds, 6 iterations, tiny networks, in each preset's loop (pen_macmimic: actor | learner with a policy
    average; pen_dexsupermimic: sequential, with the 4x imagined velocity noise): the run exits cleanly and writes its
    checkpoint, evaluated in the pen's protocol, and its logs carry clips completed and drops per world-minute. Every
    world-model / termination-head normalizer has seen the same whole batches of training worlds, at most once each."""
    d = str(tmp_path / preset)
    _run(d, "--preset", preset, *TINY)
    assert json.load(open(os.path.join(d, "args.json")))["task"] == "hand2-pen-spin"
    for f in ("ckpt_000006.safetensors", "last.safetensors", "ckpt_000006_eval.json", "done"):
        assert os.path.exists(os.path.join(d, f)), f
    log = list(csv.DictReader(open(os.path.join(d, "train_log.csv"))))
    assert [int(r["iteration"]) for r in log] == [1, 3, 6]
    for k in ("wm_loss", "fail_loss", "wm_holdout", "pi_loss", "v_loss", "clips_per_world_min", "drops_per_world_min",
              "curriculum", "it_per_s"):  # fmt: skip
        assert math.isfinite(float(log[-1][k])), k
    assert float(log[-1]["curriculum"]) == 0.0  # the curriculum starts at 40,000 common steps
    ev = list(csv.DictReader(open(os.path.join(d, "eval.csv"))))
    assert len(ev) == 1 and int(ev[0]["iteration"]) == 6
    res = json.load(open(os.path.join(d, "ckpt_000006_eval.json")))
    assert res["task"] == "hand2-pen-spin" and res["mode"] == "trained" and (res["worlds"], res["steps"]) == (8, 20)
    assert float(ev[0]["norm_return"]) == pytest.approx(res["goals_per_world_minute"], abs=1e-4)
    assert float(ev[0]["n_failed"]) == pytest.approx(res["drops_per_world_minute"], abs=1e-4)
    for k in ("clips_per_world_minute", "drops_per_world_minute", "completed_frac", "pos_err_cm", "shaft_err_deg"):
        assert math.isfinite(float(ev[0][k])), k
    t = load_tree(os.path.join(d, "last"))
    assert np.asarray(t["pi"]["net.layers.0.weight"]).shape[1] == 155
    steps, train_worlds = 16 + 2 + 3 + 2 + 3 + 2 + 3, 64 - 6  # the warm-up, then 2.5 steps per iteration; 6 held out
    assert float(np.asarray(t["pi"]["norm.count"])) == steps * 64
    counts = {float(np.asarray(t[m][k])) for m in ("wm", "fail") for k in t[m] if k.endswith("count")}
    assert len(counts) == 1 and 0 < (n := counts.pop()) <= steps * train_worlds and n % train_worlds == 0
    if preset == "pen_macmimic":
        assert "pi_live" in t and os.path.exists(os.path.join(d, "eval_live.csv"))


def test_pen_replay_bytes():
    """pen_dexsupermimic's replay (upstream's 2,048 worlds x the default 1,000 steps) stays under 8 GB: the pen
    environment's record fields with its actuator forces, without the always-zero push."""
    from supermimic_mlx.dex.buffer import DexReplay
    from supermimic_mlx.dex.pen.sim import PenEnv
    from supermimic_mlx.dex.train import pen_fields

    a = parse(["--preset", "pen_dexsupermimic"])
    f = pen_fields(PenEnv(2, nthread=2))
    assert "push" not in f and f["tau"] == ((20,), np.float32) and f["wrench"] == ((174,), np.float32)
    buf = DexReplay(a.buffer_steps, a.num_envs, f)  # zero pages: nothing is touched
    total = sum(v.nbytes for v in buf.data.values())
    assert (a.num_envs, a.buffer_steps) == (2048, 1000)
    assert total < 8e9, total / 1e9
