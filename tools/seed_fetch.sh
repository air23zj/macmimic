#!/bin/bash
# Fetch the BONES-SEED G1 motions (Hugging Face dataset bones-studio/seed, gated) into data/bones_seed/ (git-ignored):
# g1.tar.gz (23.5 GB), metadata/ and LICENSE.md, then extract g1/csv. Nothing from the dataset may enter the repository.
#
# usage: tools/seed_fetch.sh [--dir DIR] [--list FILE] [--dry-run] [--help]
#   --dir DIR    data directory (default: data/bones_seed under the repo root)
#   --list FILE  extract only the CSV members listed in FILE (one path relative to DIR per line, e.g.
#                g1/csv/DATE/NAME.csv); default: all of g1/csv, in one pass
#   --dry-run    print what would be done; no network, no files written
# Files already present are skipped, so a rerun resumes. The archive is kept after extraction: tools never delete data.
# Access is your own act: accept the licence on Hugging Face and run `hf auth login` first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO=bones-studio/seed
URL=https://huggingface.co/datasets/$REPO
MIN_FREE_GB=${SEED_MIN_FREE_GB:-60}  # archive + extraction; the env override exists for tests
DIR="$ROOT/data/bones_seed"
LIST=""
DRY=0

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "seed_fetch.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dir) [ $# -ge 2 ] || die "--dir needs a value"; DIR=$2; shift 2;;
    --list) [ $# -ge 2 ] || die "--list needs a value"; LIST=$2; shift 2;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage; exit 0;;
    *) die "unknown argument: $1 (see --help)";;
  esac
done

if [ -n "$LIST" ]; then
  [ -f "$LIST" ] || die "list file not found: $LIST"
  LIST=$(cd "$(dirname "$LIST")" && pwd)/$(basename "$LIST")
  N=$(grep -c . "$LIST" || true)
  WHAT="$N listed CSVs"
else
  WHAT="all of g1/csv"
fi

if [ "$DRY" = 1 ]; then
  echo "dry run: nothing is downloaded or written"
  echo "would check: hf auth whoami; free disk >= $MIN_FREE_GB GB under $DIR"
  echo "would download from $URL (skipping files already present) into $DIR:"
  echo "  g1.tar.gz, metadata/, LICENSE.md"
  echo "would extract $WHAT from $DIR/g1.tar.gz (g1/csv) into $DIR; the archive is kept"
  exit 0
fi

command -v hf >/dev/null || die "the hf CLI is not installed (pip install huggingface_hub)"
if ! hf auth whoami >/dev/null 2>&1; then
  die "not logged in to Hugging Face: log in with 'hf auth login' using the Hugging Face account that accepted the BONES-SEED licence at $URL"
fi

mkdir -p "$DIR"
FREE_GB=$(df -Pk "$DIR" | awk 'NR==2 {print int($4 / 1048576)}')
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
  die "not enough free disk under $DIR: $FREE_GB GB free, $MIN_FREE_GB GB needed (archive plus extraction)"
fi

dl() { hf download "$REPO" "$@" --type dataset --local-dir "$DIR"; }
[ -f "$DIR/g1.tar.gz" ] || dl g1.tar.gz
[ -f "$DIR/LICENSE.md" ] || dl LICENSE.md
if [ -z "$(ls -A "$DIR/metadata" 2>/dev/null)" ]; then dl --include 'metadata/*'; fi

echo "extracting $WHAT from $DIR/g1.tar.gz"
if [ -n "$LIST" ]; then
  tar -xzf "$DIR/g1.tar.gz" -C "$DIR" -T "$LIST"
else
  tar -xzf "$DIR/g1.tar.gz" -C "$DIR" g1/csv
fi
echo "CSVs under $DIR/g1/csv: $(find "$DIR/g1/csv" -name '*.csv' | wc -l | tr -d ' ')"
echo
echo "Licence: $DIR/LICENSE.md"
echo "BONES-SEED is confidential and may not be redistributed in any portion: keep it out of the repository."
echo "Any public display of results derived from it carries 'Motion Data by Bones Studio' (https://bones.studio/)."
