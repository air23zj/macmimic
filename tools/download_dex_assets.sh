#!/bin/bash
# Download the Wuji hand assets for the Dex-Supermimic port (supermimic_mlx.dex) into data/dex/, at pinned commits:
#   data/dex/wuji-description/   Wuji Hand 1 / Hand 2 MJCF and meshes (MIT, Copyright (c) 2025 Wuji Technology)
#   data/dex/wuji-mjlab/         Wuji's task assets: in-hand cube, pen, the reorient calibration jig (Apache-2.0,
#                                Copyright 2026 Wuji Technology Co., Ltd.; LICENSE and NOTICE alongside)
#   data/dex/pen_spin/           Wuji's retargeted pen-spin clips (clips/) and recipes (recipe/), from the v2026.10.22
#                                release assets zip; every clip is verified against its group's index.json sha256
set -euo pipefail
cd "$(dirname "$0")/.."
WUJI_DESCRIPTION=829c9aa27cb12c3a49d5b8d63c9869dd8f656702  # wuji-mjlab's submodule pointer at the commit below
WUJI_MJLAB=5fcc7118b3c49ecae160802544791f1488badb14
OUT=data/dex
PEN_ZIP_URL=https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.10.22/wuji-mjlab-v2026.10.22-assets.zip
mkdir -p "$OUT"

fetch() {  # fetch <url> <commit> <dir>: a shallow checkout of one commit
  local url=$1 commit=$2 dir=$3
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ]; then return; fi
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" remote add origin "$url"
  git -C "$dir" fetch -q --depth 1 origin "$commit"
  git -C "$dir" checkout -q FETCH_HEAD
}

fetch https://github.com/wuji-technology/wuji-description.git "$WUJI_DESCRIPTION" "$OUT/wuji-description"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fetch https://github.com/wuji-technology/wuji-mjlab.git "$WUJI_MJLAB" "$TMP/wuji-mjlab"
rm -rf "$OUT/wuji-mjlab"
mkdir -p "$OUT/wuji-mjlab"
cp "$TMP/wuji-mjlab/LICENSE" "$TMP/wuji-mjlab/NOTICE" "$OUT/wuji-mjlab/"
cp -R "$TMP/wuji-mjlab/src/wuji_mjlab/assets/objects" "$OUT/wuji-mjlab/objects"
mkdir -p "$OUT/wuji-mjlab/robots/wuji_hand2"
cp -R "$TMP/wuji-mjlab/src/wuji_mjlab/assets/robots/wuji_hand2/meshes" "$OUT/wuji-mjlab/robots/wuji_hand2/meshes"
find "$OUT/wuji-mjlab" -name "*.py" -delete
echo "hand models: $(find "$OUT/wuji-description" -name '*.xml' | wc -l | tr -d ' ') MJCF files; task assets: $(du -sh "$OUT/wuji-mjlab" | cut -f1)"

verify_clips() {  # verify_clips <clips dir>: every clip's sha256 against its group's index.json; non-zero on a mismatch
  python3 - "$1" <<'PY'
import hashlib, json, sys
from pathlib import Path

root, n, bad = Path(sys.argv[1]), 0, []
for index in sorted(root.glob("*/index.json")):
    for clip in json.loads(index.read_text())["clips"]:
        n += 1
        path = index.parent / clip["file"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
            bad.append(str(path))
if bad or not n:
    sys.exit(f"pen-spin clip verification FAILED ({len(bad)} bad of {n}): {bad[:5]}")
print(f"pen-spin clips: {n} verified")
PY
}

PEN="$OUT/pen_spin"
if [ -d "$PEN/clips" ] && [ -d "$PEN/recipe" ] && verify_clips "$PEN/clips" >/dev/null 2>&1; then
  echo "pen-spin clips: present and verified"
else
  curl -fsSL "$PEN_ZIP_URL" -o "$TMP/assets.zip"
  ROOT=wuji-mjlab-v2026.10.22-assets/pen_spin/data
  unzip -q "$TMP/assets.zip" "$ROOT/rawdata/clips/*" "$ROOT/recipe/*" -d "$TMP/pen"
  verify_clips "$TMP/pen/$ROOT/rawdata/clips"
  rm -rf "$PEN"
  mkdir -p "$PEN"
  mv "$TMP/pen/$ROOT/rawdata/clips" "$PEN/clips"
  mv "$TMP/pen/$ROOT/recipe" "$PEN/recipe"
fi
