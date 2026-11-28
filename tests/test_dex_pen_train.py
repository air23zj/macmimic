"""The pen spin in the hand trainer (supermimic_mlx.dex.train --task hand2-pen-spin): a short run on tiny networks in
each preset's loop exits cleanly with a checkpoint and the pen's logs; the replay of upstream's 2,048 worlds fits in
memory; the two pen presets hold their recipes; the reorient-only options are errors for the pen (and the pen's for
the reorient tasks); the reorient presets are as committed.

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


def test_pen_presets():
    """pen_dexsupermimic: Dex-Supermimic's pen recipe (its reorient hyperparameters on 2,048 worlds, Adam everywhere,
    the 4x imagined velocity noise). pen_macmimic: macmimic30's levers that carry over (no cube symmetry, no hand-in-cube
    world-model inputs, no staggered starts) on 1,024 worlds, the simulator's velocity noise. Both: recipe 03, the
    termination head from iteration 800, the upstream evaluation's 2,000 steps."""
    a = parse(["--preset", "pen_dexsupermimic"])
    want = dict(task="hand2-pen-spin", num_envs=2048, wm_hidden="2048,2048,2048", wm_batches=10, wm_opt="adam",
                wm_lr_mult=1.0, utd=0.4, horizon=32, pi_batch=1024, pi_opt="adam", pi_lr_mult=1.0, pi_ema=0.0,
                action_noise=0.1, imag_vel_noise_4x=True, iterations=8000, overlap=False, head_true_memory="recorded")  # fmt: skip
    for k, v in want.items():
        assert getattr(a, k) == v, k
    b = parse(["--preset", "pen_macmimic"])
    want = dict(task="hand2-pen-spin", num_envs=1024, wm_hidden="768,768,768", wm_batches=6, wm_opt="muon",
                wm_lr_mult=8.0, wm_only_iters=0, pi_batch=2048, action_noise=0.5, pi_lr_mult=4.0, pi_ema=0.99,
                overlap=True, critic_rows=8192, precision="bf16", ln_bf16=True, fk_grad="analytic",
                head_true_memory="next", imag_vel_noise_4x=False, wm_cube_sym=False, wm_hand_geom=False,
                wm_hand_sdf=False, stagger_starts=False)  # fmt: skip
    for k, v in want.items():
        assert getattr(b, k) == v, k
    for p in (a, b):
        assert p.recipe == "03" and p.eval_steps == 2000
        assert p.wm_only_iters + p.failure_warmup_iters == 800  # the trainer's switch iteration


REORIENT_ONLY = [["--wm_cube_sym"], ["--imag_goal_frac", "0.25"], ["--wm_gravity"], ["--wm_hand_geom"], ["--wm_hand_sdf"],
                 ["--wm_hand_vel"], ["--wm_geom_reuse_fk"], ["--wm_geom_sg"], ["--wm_kin_prior"], ["--stagger_starts"],
                 ["--imag_obs_noise", "no_outliers"], ["--exact_com"], ["--release_layout"], ["--hard_task"]]  # fmt: skip


def _error(capsys) -> str:
    """argparse's error line (the usage line before it names every flag)."""
    line = capsys.readouterr().err.strip().splitlines()[-1]
    assert " error: " in line, line
    return line


@pytest.mark.parametrize("flag", REORIENT_ONLY, ids=lambda f: f[0])
def test_reorient_options_rejected_for_the_pen(flag, capsys):
    with pytest.raises(SystemExit):
        parse(["--preset", "pen_macmimic", *flag])
    assert " ".join(flag if flag[0] == "--imag_obs_noise" else flag[:1]) in _error(capsys)


def test_task_presets_and_options_are_checked(capsys):
    """A reorient preset's cube options on the pen, a pen preset or a pen option on a reorient task: errors."""
    for argv, name in ((["--task", "hand2-pen-spin", "--preset", "macmimic25"], "pen presets"),
                       (["--preset", "pen_macmimic", "--task", "hand2-reorient"], "--preset pen_macmimic"),
                       (["--imag_vel_noise_4x"], "--imag_vel_noise_4x"), (["--task", "hand1-reorient", "--recipe", "03"], "--recipe")):  # fmt: skip
        with pytest.raises(SystemExit):
            parse(argv)
        assert name in _error(capsys), argv
    parse(["--task", "hand2-pen-spin", "--preset", "pen_macmimic", "--imag_obs_noise", "off"])  # nothing cube-specific


# parse(["--preset", "macmimic25"]) before the pen task (81686f2), plus the pen-only options at their defaults
DEFAULTS_81686F2 = {
    "preset": "dexsupermimic", "task": "hand2-reorient", "log_dir": "logs/dex/run", "seed": 0, "num_envs": 1024,
    "iterations": 8000, "max_hours": None, "init_from": None, "init_parts": "wm,fail", "stop_after": None,
    "buffer_steps": 1000, "warmup_steps": 64, "utd": 0.4, "wm_hidden": "2048,2048,2048", "wm_batches": 10,
    "wm_batch": 2048, "wm_window": 8, "wm_failure_frac": 0.25, "wm_failure_horizon": 16, "wm_only_iters": 500,
    "failure_warmup_iters": 300, "wm_lr_mult": 1.0, "pi_lr_mult": 1.0, "critic_lr_mult": 1.0, "pi_lr_end_mult": None,
    "pi_lr_decay_from": 0, "pi_lr_decay_to": 1, "imag_obs_noise": "full", "pi_batch": 1024, "fk_grad": "autodiff",
    "imag_goal_frac": 0.0, "imag_goal_max": 1.0, "pi_steps": 1, "failure_clip": 0.1, "act_grad_clip": 0.0,
    "horizon": 32, "pi_lam": 1.0, "critic_epochs": 5, "critic_minibatches": 4, "critic_rows": 0, "lr": 0.0002,
    "lr_decay_iters": 250000, "lr_final_ratio": 0.03, "action_noise": 0.1, "action_noise_spread": 0.0,
    "action_noise_rho": 0.0, "action_noise_end": None, "action_noise_decay_to": 1, "late_from": 0,
    "late_pi_batch": None, "late_wm_batches": None, "late_critic_epochs": None, "late_head_every": None, "pi_ema": 0.0,
    "pi_opt": "adam", "pi_muon_scale": 0.2, "pi_beta1": 0.9, "pi_beta2": 0.95, "wm_opt": "adam", "start_recent": 0,
    "wm_hand_geom": False, "wm_geom_reuse_fk": False, "wm_hand_sdf": False, "wm_hand_vel": False,
    "wm_kin_prior": False, "wm_geom_sg": False, "head_every": 1, "stagger_starts": False, "wm_gravity": False,
    "wm_cube_sym": False, "wm_wd": 0.0, "precision": "auto", "ln_bf16": False, "hard_task": False, "exact_com": False,
    "release_layout": False, "head_true_memory": "recorded", "holdout_every": 50, "log_every": 50, "ckpt_every": 500,
    "eval_envs": 64, "eval_steps": 1500, "keep_all_ckpts": False, "profile": False, "overlap": False,
    "sim_threads": None,
}  # fmt: skip
MACMIMIC25_81686F2 = {
    "preset": "macmimic25", "wm_hidden": "768,768,768", "wm_batches": 6, "wm_only_iters": 0, "wm_lr_mult": 8.0,
    "pi_lr_mult": 4.0, "pi_batch": 2048, "fk_grad": "analytic", "critic_rows": 8192, "action_noise": 0.5,
    "pi_ema": 0.99, "wm_opt": "muon", "wm_hand_geom": True, "wm_hand_sdf": True, "stagger_starts": True,
    "wm_cube_sym": True, "precision": "bf16", "ln_bf16": True, "head_true_memory": "next", "overlap": True,
}  # fmt: skip
PEN_ONLY = {"recipe": "03", "imag_vel_noise_4x": False, "imag_starts_holdout": False, "freeze_head": False,
            "action_noise_decay_from": 0}


def test_reorient_presets_unchanged():
    assert vars(parse(["--preset", "macmimic25"])) == DEFAULTS_81686F2 | MACMIMIC25_81686F2 | PEN_ONLY
    assert vars(parse([])) == DEFAULTS_81686F2 | PEN_ONLY
