#!/bin/bash
# Fetch Dollhouse Robotics' T-pose trim manifest for BONES-SEED into data/bones_seed/tpose_trims/ (git-ignored), at a
# pinned commit of https://github.com/DollhouseRobotics/bones-seed-tpose-trims, and verify it against its SHA256SUMS.
# The manifest repo has no licence: it is downloaded at setup, never vendored or committed.
#
# usage: tools/seed_tpose_trims.sh [--dir DIR] [--dry-run] [--help]
#   --dir DIR   BONES-SEED data directory (default: data/bones_seed under the repo root)
#   --dry-run   print what would be done; no network, no files written
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=716b7d104144b568acd2273957f7c8778923a58d
BASE=https://raw.githubusercontent.com/DollhouseRobotics/bones-seed-tpose-trims/$COMMIT
FILES="bones_seed_tpose_trims.csv bones_seed_tpose_trims.json SHA256SUMS"
DIR="$ROOT/data/bones_seed"
DRY=0

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "seed_tpose_trims.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dir) [ $# -ge 2 ] || die "--dir needs a value"; DIR=$2; shift 2;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage; exit 0;;
    *) die "unknown argument: $1 (see --help)";;
  esac
done

OUT="$DIR/tpose_trims"
if [ "$DRY" = 1 ]; then
  echo "dry run: nothing is downloaded or written"
  echo "would download at commit $COMMIT into $OUT:"
  for f in $FILES; do echo "  $BASE/$f"; done
  echo "would verify with: shasum -a 256 -c SHA256SUMS"
  exit 0
fi

mkdir -p "$OUT"
for f in $FILES; do curl -sfL -o "$OUT/$f" "$BASE/$f" || die "download failed: $BASE/$f"; done
(cd "$OUT" && shasum -a 256 -c SHA256SUMS) || die "checksum verification FAILED in $OUT"
echo "T-pose trims verified in $OUT (commit $COMMIT)"
