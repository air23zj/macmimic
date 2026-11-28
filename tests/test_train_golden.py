"""Bit-identity guard for the trainer: a shrunk `--preset macmimic` run (32 worlds, 64-unit networks, 14 iterations,
with the preset's --overlap and the other systems flags, which reproduce bit for bit: two runs gave identical digests;
the schedule flags make one probe sweep (iterations 4 to 7, on the worker thread, with its focus-replay draw) and the
policy batch switch (iteration 4) happen inside the run) must end in the same checkpoint and log as the one recorded
in tests/data/train_golden.json. New trainer options must leave this run unchanged when off. To re-record after an
intended change, run the stored arguments and put the output of tools/train_digest.py in the file, with the new
commit."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from train_digest import digest  # noqa: E402


@pytest.mark.skipif(not (ROOT / "data" / "lafan1_g1").is_dir(), reason="data/lafan1_g1 is missing: run tools/download_data.sh")
def test_short_humanoid_run_matches_golden(tmp_path):
    golden = json.loads((ROOT / "tests" / "data" / "train_golden.json").read_text())
    cmd = [sys.executable, "-m", "supermimic_mlx.train", *golden["args"], "--log_dir", str(tmp_path)]
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert digest(str(tmp_path)) == golden["digest"]
