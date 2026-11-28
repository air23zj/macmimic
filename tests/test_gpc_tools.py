"""The evaluator's option helpers (run_options, require_plain_run), the lazy simulator, and the tools that build a
default MDP and simulator refusing a GPC checkpoint (checked on a checkpoint with no weights: the tools exit before
building anything)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from supermimic_mlx.checkpoint import save_tree
from supermimic_mlx.evaluate import gpc_options_on, require_plain_run, run_options

ROOT = Path(__file__).resolve().parent.parent
BASE = {"goal_frames": 10, "hist": 10, "enc_hidden": "8", "dec_hidden": "8"}


def test_run_options_reads_each_key_and_defaults_missing_ones_off():
    assert run_options({}) == (False, False, False)
    assert run_options({"pi_proprio_only": True}) == (True, False, False)
    assert run_options({"goal_robot_relative": True}) == (False, True, False)
    assert run_options({"self_collision": True}) == (False, False, True)
    on = {"pi_proprio_only": 1, "goal_robot_relative": 1, "self_collision": 1, "pi_fsq": "16x7"}
    assert run_options(on) == (True, True, True)
    assert run_options({"pi_fsq": "16x7"}) == (False, False, False)  # the code is the policy's, not the environment's


def test_require_plain_run_refuses_any_gpc_option_and_names_it():
    require_plain_run({}, "tool")
    require_plain_run(BASE | {"pi_fsq": "", "pi_proprio_only": False}, "tool")
    flags = (("pi_fsq", "16x7"), ("pi_proprio_only", True), ("goal_robot_relative", True), ("self_collision", True))
    for key, val in flags:
        assert gpc_options_on(BASE | {key: val}) == [key]
        with pytest.raises(SystemExit, match=f"tool.*--{key}"):
            require_plain_run(BASE | {key: val}, "tool")


@pytest.mark.parametrize("tool", ["probe_failmap", "move_diag"])
def test_tools_with_the_default_simulator_refuse_a_gpc_checkpoint(tool, tmp_path):
    args = BASE | {"pi_fsq": "16x7", "pi_proprio_only": True, "goal_robot_relative": True, "self_collision": True}
    save_tree(str(tmp_path / "ckpt"), {"pi": {"w": mx.zeros((1,))}, "meta": {"args": args}})
    cmd = [sys.executable, str(ROOT / "tools" / f"{tool}.py"), str(tmp_path / "ckpt")]
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300,
                          env=os.environ | {"PYTHONPATH": str(ROOT / "src")})
    assert done.returncode != 0 and f"{tool}: this checkpoint was trained with GPC tracker options" in done.stderr, \
        done.stderr[-1500:]
    assert json.loads((tmp_path / "ckpt.json").read_text())["args"]["pi_fsq"] == "16x7"


@pytest.mark.skipif(not (ROOT / "data" / "lafan1_g1").is_dir(), reason="data/lafan1_g1 is missing")
def test_evaluator_builds_the_simulator_once_for_the_first_checkpoints_options():
    from supermimic_mlx.evaluate import Evaluator

    ev = Evaluator(nthread=1, clips=["walk1_subject1", "run1_subject2"])
    assert ev.env is None  # nothing is built until a checkpoint asks
    gpc = {"pi_proprio_only": True, "goal_robot_relative": True, "self_collision": True}
    ev._configure(gpc)
    env, mdp = ev.env, ev.mdp
    assert mdp.obs_dim == 93 and mdp.goal_robot_relative and ev.opts == (True, True, True)
    ev._configure(gpc | {"pi_fsq": "16x7"})  # the same environment options: no rebuild
    assert ev.env is env and ev.mdp is mdp
    ev._configure({})  # a checkpoint with other options: rebuilt
    assert ev.env is not env and ev.mdp.obs_dim == 99 and ev.opts == (False, False, False)
