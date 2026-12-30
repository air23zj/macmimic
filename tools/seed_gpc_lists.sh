#!/bin/bash
# Fetch super-gpc's two BONES-SEED clip lists into data/bones_seed/super_gpc/ (git-ignored), at a pinned commit of
# https://github.com/DollhouseRobotics/super-gpc (Apache-2.0), and verify their SHA-256:
#   removed-shaking-motions.csv  the clips super-gpc removed for convulsing or shaking (docs/)
#   get_down_cfg.py              its get-down CoLA config, whose REFERENCE_CLIPS are the five AMP takes
# tools/seed_select.py reads both. They name BONES-SEED clips, which the dataset licence keeps confidential, so they
# are downloaded at setup and never vendored or committed.
#
# usage: tools/seed_gpc_lists.sh [--dir DIR] [--dry-run] [--help]
#   --dir DIR   BONES-SEED data directory (default: data/bones_seed under the repo root)
#   --dry-run   print what would be done; no network, no files written
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=b5639f06e44ec644f916af02b3211f8a8eb9b5b6
BASE=https://raw.githubusercontent.com/DollhouseRobotics/super-gpc/$COMMIT
# path in the repo, then the file's SHA-256 at that commit
FILES="docs/removed-shaking-motions.csv:ce6b974184d7b85a76c6eaaccc83b2a2ca4d5c65fe95ba9224d76f78c7b0b33a
src/super_gpc/tasks/get_down/rl/get_down_cfg.py:2fee12fd53253fbc4756195b123923994d39b996c4c0b1d45832dffdd74db9fa"
DIR="$ROOT/data/bones_seed"
DRY=0

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "seed_gpc_lists.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dir) [ $# -ge 2 ] || die "--dir needs a value"; DIR=$2; shift 2;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage; exit 0;;
    *) die "unknown argument: $1 (see --help)";;
  esac
done

OUT="$DIR/super_gpc"
if [ "$DRY" = 1 ]; then
  echo "dry run: nothing is downloaded or written"
  echo "would download at commit $COMMIT into $OUT:"
  for e in $FILES; do echo "  $BASE/${e%%:*} (sha256 ${e##*:})"; done
  exit 0
fi

mkdir -p "$OUT"
for e in $FILES; do
  path=${e%%:*}; want=${e##*:}; f="$OUT/$(basename "$path")"
  curl -sfL -o "$f" "$BASE/$path" || die "download failed: $BASE/$path"
  got=$(shasum -a 256 "$f" | cut -d' ' -f1)
  [ "$got" = "$want" ] || die "checksum mismatch for $f: got $got, want $want"
done
echo "super-gpc clip lists verified in $OUT (commit $COMMIT)"
