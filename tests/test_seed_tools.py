"""BONES-SEED fetch tools: argument handling, dry runs, the not-logged-in error, a stubbed `hf` download. No network."""

import os
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FETCH = ROOT / "tools" / "seed_fetch.sh"
TRIMS = ROOT / "tools" / "seed_tpose_trims.sh"
GPC = ROOT / "tools" / "seed_gpc_lists.sh"

# A stub `hf`: `auth whoami` logs in or not (STUB_HF_LOGIN), `download` writes synthetic files and logs its arguments.
STUB = r"""#!/bin/bash
if [ "$1" = auth ] && [ "$2" = whoami ]; then
  if [ "${STUB_HF_LOGIN:-0}" = 1 ]; then echo "stubuser"; exit 0; fi
  echo "Not logged in"; exit 1
fi
if [ "$1" = download ]; then
  echo "$*" >> "$STUB_HF_LOG"
  dir=""; files=()
  shift 2
  while [ $# -gt 0 ]; do
    case "$1" in
      --local-dir) dir=$2; shift 2;;
      --type|--include) shift 2;;
      *) files+=("$1"); shift;;
    esac
  done
  mkdir -p "$dir/metadata"
  for f in "${files[@]}"; do
    case "$f" in
      g1.tar.gz) cp "$STUB_HF_ARCHIVE" "$dir/g1.tar.gz";;
      LICENSE.md) echo "stub licence" > "$dir/LICENSE.md";;
    esac
  done
  echo stub > "$dir/metadata/seed_metadata_v000.csv"
  exit 0
fi
exit 2
"""


@pytest.fixture
def env(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    hf = bindir / "hf"
    hf.write_text(STUB)
    hf.chmod(0o755)
    e = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", STUB_HF_LOG=str(tmp_path / "hf.log"))
    e.pop("SEED_MIN_FREE_GB", None)
    return e


def run(script, *args, env=None):
    return subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=env, timeout=60)


@pytest.mark.parametrize("script", [FETCH, TRIMS, GPC])
def test_help_and_bad_arguments(script, env, tmp_path):
    r = run(script, "--help", env=env)
    assert r.returncode == 0 and "--dir" in r.stdout and "--dry-run" in r.stdout
    r = run(script, "--bogus", env=env)
    assert r.returncode != 0 and "--bogus" in r.stderr
    r = run(script, "--dir", env=env)  # missing value
    assert r.returncode != 0 and "--dir" in r.stderr


def test_fetch_dry_run_makes_nothing_and_needs_no_login(env, tmp_path):
    d = tmp_path / "seed"
    r = run(FETCH, "--dir", str(d), "--dry-run", env=env)
    assert r.returncode == 0, r.stderr
    for word in ("g1.tar.gz", "metadata", "LICENSE.md", "g1/csv", "bones-studio/seed"):
        assert word in r.stdout
    assert not d.exists() and not Path(env["STUB_HF_LOG"]).exists()


def test_fetch_dry_run_with_list(env, tmp_path):
    lst = tmp_path / "list.txt"
    lst.write_text("g1/csv/20250101/a.csv\ng1/csv/20250101/b.csv\n")
    r = run(FETCH, "--dir", str(tmp_path / "seed"), "--dry-run", "--list", str(lst), env=env)
    assert r.returncode == 0 and "2 listed" in r.stdout
    r = run(FETCH, "--dir", str(tmp_path / "seed"), "--dry-run", "--list", str(tmp_path / "missing.txt"), env=env)
    assert r.returncode != 0 and "missing.txt" in r.stderr


def test_fetch_not_logged_in(env, tmp_path):
    d = tmp_path / "seed"
    r = run(FETCH, "--dir", str(d), env=env)
    assert r.returncode != 0
    assert "hf auth login" in r.stderr and "https://huggingface.co/datasets/bones-studio/seed" in r.stderr
    assert not Path(env["STUB_HF_LOG"]).exists()


def test_fetch_low_disk(env, tmp_path):
    env = dict(env, STUB_HF_LOGIN="1", SEED_MIN_FREE_GB="99999999")
    r = run(FETCH, "--dir", str(tmp_path / "seed"), env=env)
    assert r.returncode != 0 and "free" in r.stderr and "99999999" in r.stderr
    assert not Path(env["STUB_HF_LOG"]).exists()


def make_archive(tmp_path):
    src = tmp_path / "src"
    for name in ("a", "b"):
        f = src / "g1" / "csv" / "20250101" / f"{name}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x\n")
    arc = tmp_path / "arc.tar.gz"
    with tarfile.open(arc, "w:gz") as t:
        t.add(src / "g1", arcname="g1")
    return arc


def test_fetch_stubbed_download_extract_keeps_archive_and_prints_licence(env, tmp_path):
    env = dict(env, STUB_HF_LOGIN="1", SEED_MIN_FREE_GB="0", STUB_HF_ARCHIVE=str(make_archive(tmp_path)))
    d = tmp_path / "seed"
    lst = tmp_path / "list.txt"
    lst.write_text("g1/csv/20250101/a.csv\n")
    r = run(FETCH, "--dir", str(d), "--list", str(lst), env=env)
    assert r.returncode == 0, r.stderr
    assert (d / "g1/csv/20250101/a.csv").exists() and not (d / "g1/csv/20250101/b.csv").exists()
    assert (d / "g1.tar.gz").exists()  # tools never delete data
    assert str(d / "LICENSE.md") in r.stdout and "confidential" in r.stdout and "redistribut" in r.stdout
    # a second run skips what is present: no new download calls
    n = len(Path(env["STUB_HF_LOG"]).read_text().splitlines())
    r = run(FETCH, "--dir", str(d), env=env)  # no list: extract everything
    assert r.returncode == 0, r.stderr
    assert (d / "g1/csv/20250101/b.csv").exists()
    assert len(Path(env["STUB_HF_LOG"]).read_text().splitlines()) == n


def test_trims_dry_run(env, tmp_path):
    d = tmp_path / "seed"
    r = run(TRIMS, "--dir", str(d), "--dry-run", env=env)
    assert r.returncode == 0, r.stderr
    for word in ("716b7d104144b568acd2273957f7c8778923a58d", "bones_seed_tpose_trims.csv", "SHA256SUMS", "tpose_trims"):
        assert word in r.stdout
    assert not d.exists()


def test_gpc_lists_dry_run(env, tmp_path):
    d = tmp_path / "seed"
    r = run(GPC, "--dir", str(d), "--dry-run", env=env)
    assert r.returncode == 0, r.stderr
    for word in (
        "b5639f06e44ec644f916af02b3211f8a8eb9b5b6",
        "removed-shaking-motions.csv",
        "get_down_cfg.py",
        "super_gpc",
    ):
        assert word in r.stdout
    assert not d.exists()
