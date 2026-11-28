"""The GPC tracker through the trainer and the evaluator: short subprocess runs at the golden run's sizes
(tests/data/train_golden.json), a GPC checkpoint and an old one (a run from before the GPC flags: its arguments without
the new keys) evaluated, and --init_from an old run."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from train_digest import digest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / "tests" / "data" / "train_golden.json").read_text())
assert GOLDEN["args"][:2] == ["--preset", "macmimic"]
SIZE = GOLDEN["args"][2:]  # the golden run's shrunk sizes and schedule (one probe sweep, the policy-batch switch)
NEW_KEYS = ("pi_fsq", "pi_proprio_only", "goal_robot_relative", "self_collision")
CODE_KEYS = ("tok_ppl", "tok_entropy_ratio", "code_distinct", "extreme_frac")
LOG_KEYS = CODE_KEYS + ("tok_ppl_min", "levels_used")  # the training log and CSV
EVAL_KEYS = LOG_KEYS + ("tok_ppl_each", "level_entropy_ratio")  # the evaluation's JSON
CLIPS = "walk1_subject1,run1_subject2"

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "lafan1_g1").is_dir(),
                                reason="data/lafan1_g1 is missing: run tools/download_data.sh")  # fmt: skip


def _run(*cmd) -> str:
    done = subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def _evaluate(ckpt: Path) -> dict:
    out = _run("supermimic_mlx.evaluate", "--ckpt", str(ckpt), "--clips", CLIPS, "--threads", "2")
    out = "\n" + out
    return json.loads(out[out.rindex("\n{\n") + 1 :])  # the indented object printed last (not an earlier `{`)


@pytest.fixture(scope="module")
def gpc_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("gpc_tracker")
    return d, _run("supermimic_mlx.train", "--preset", "gpc_tracker", *SIZE, "--log_dir", str(d))


@pytest.fixture(scope="module")
def old_run(tmp_path_factory):
    """The golden command's run with its arguments (args.json and the checkpoints' metadata) written back without the
    new keys, as a run from before them."""
    d = tmp_path_factory.mktemp("old")
    _run("supermimic_mlx.train", *GOLDEN["args"], "--log_dir", str(d))
    a = json.loads((d / "args.json").read_text())
    assert all(k in a for k in NEW_KEYS)
    (d / "args.json").write_text(json.dumps({k: v for k, v in a.items() if k not in NEW_KEYS}))
    for p in [d / "ckpt_000014.json", d / "last.json"]:
        meta = json.loads(p.read_text())
        meta["args"] = {k: v for k, v in meta["args"].items() if k not in NEW_KEYS}
        p.write_text(json.dumps(meta))
    return d


def test_gpc_tracker_trains_a_few_iterations_and_logs_code_stats(gpc_run):
    d, stdout = gpc_run
    a = json.loads((d / "args.json").read_text())
    assert [a[k] for k in NEW_KEYS] == ["16x7", True, True, True]
    assert (d / "ckpt_000014.safetensors").exists() and (d / "last.safetensors").exists()
    rows = list(csv.DictReader(open(d / "train_log.csv")))
    assert len(rows) == 14
    for r in rows:
        assert all(math.isfinite(float(r[k])) for k in LOG_KEYS), r
        assert 1.0 <= float(r["tok_ppl_min"]) <= float(r["tok_ppl"]) and 1.0 <= float(r["levels_used"]) <= 7.0, r
        assert 1.0 <= float(r["tok_ppl"]) <= 2401.0, r
        assert 0.0 < float(r["code_distinct"]) <= 1.0 and 0.0 <= float(r["extreme_frac"]) <= 1.0, r
    assert int(rows[-1]["nonfinite"]) == 0
    lines = [x for x in stdout.splitlines() if x.startswith("it ")]
    assert len(lines) == 14 and all(f"{k} " in x for x in lines for k in LOG_KEYS)
    assert "--eprobe it 7" in stdout  # the probe sweep ran (robot-relative goals on the probe worlds)


def test_gpc_run_is_deterministic(gpc_run, tmp_path):
    """The same tiny GPC run twice ends in the same checkpoint and log (the hill-climb's A/Bs rely on bit-identity)."""
    _run("supermimic_mlx.train", "--preset", "gpc_tracker", *SIZE, "--log_dir", str(tmp_path))
    assert digest(str(tmp_path)) == digest(str(gpc_run[0]))


def test_batched_and_single_evaluators_give_the_same_results_and_code_stats(gpc_run):
    from supermimic_mlx.checkpoint import load_tree
    from supermimic_mlx.evaluate import BatchEvaluator, Evaluator

    ck = load_tree(str(gpc_run[0] / "ckpt_000014"))
    one = Evaluator(nthread=2).evaluate(ck)
    many = BatchEvaluator(1, nthread=2).evaluate([ck])[0]
    assert many["norm_return"] == pytest.approx(one["norm_return"], rel=1e-4) and many["failed"] == one["failed"]
    for k in EVAL_KEYS:
        assert many[k] == pytest.approx(one[k], rel=1e-4), k


def test_evaluate_reads_a_gpc_checkpoint_and_an_old_one(gpc_run, old_run):
    res = _evaluate(gpc_run[0] / "ckpt_000014")
    assert all(k in res for k in EVAL_KEYS), res
    assert 1.0 <= res["tok_ppl"] <= 2401.0 and len(res["tok_ppl_each"]) == 4 and 1.0 <= res["levels_used"] <= 7.0
    assert "pi_fsq" not in json.loads((old_run / "ckpt_000014.json").read_text())["args"]
    old = _evaluate(old_run / "ckpt_000014")
    assert "norm_return" in old and not any(k in old for k in EVAL_KEYS), old


def test_init_from_an_old_run_takes_over_its_networks_with_the_new_options_off(old_run, tmp_path):
    # the preset turns the network options on; --init_from takes them over from the source run, which predates them
    _run("supermimic_mlx.train", "--preset", "gpc_tracker", *SIZE, "--iterations", "3", "--ckpt_every", "3",
         "--init_from", str(old_run), "--log_dir", str(tmp_path))  # fmt: skip
    a = json.loads((tmp_path / "args.json").read_text())
    assert (a["pi_fsq"], a["pi_proprio_only"], a["goal_robot_relative"], a["pi_ref_skip"]) == ("", False, False, True)
    assert (tmp_path / "ckpt_000003.safetensors").exists()
    assert "tok_ppl" not in open(tmp_path / "train_log.csv").readline()
