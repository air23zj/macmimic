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
# The release zip is not pinned itself: each group's index.json is (sha256 of the file as released), and every clip is
# verified against its index. Together they detect a replaced release asset, not only a corrupt download.
PEN_INDEX_SHA256="01_single_axis=6c54af099db79b34750acae9ebc549980c99c67a246780d95b0ba11642d09c34
02_continuous_single_axis=713bfedcc0beb859f8b7c43d93cf43eab52453f697c8f09bfe50daafa0ee0905
03_continuous_multi_axis=2c3e081f62ee8939ad6770000bb32e126d1385400acd30e2b1a5edbb34ec0733
04_stable_grasp_rotation=ea3bf18660ae3851035cb4ff996337861c884baf9aebde1c52f72b3ca3e782d3
05_multi_axis_two_rotations=f1505e204ce241b5c80dc6a8258230a89fbd87ef1ff96e4aef455387ead6e258"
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

verify_clips() {  # verify_clips <clips dir>: each index.json against its pinned sha256, every clip against its index
  python3 - "$1" "$PEN_INDEX_SHA256" <<'PY'
import hashlib, json, sys
from pathlib import Path

root, n, bad = Path(sys.argv[1]), 0, []
pinned = dict(line.split("=") for line in sys.argv[2].split())
if sorted(p.parent.name for p in root.glob("*/index.json")) != sorted(pinned):
    sys.exit(f"pen-spin clip verification FAILED: groups {sorted(p.parent.name for p in root.glob('*/index.json'))}")
for index in sorted(root.glob("*/index.json")):
    if hashlib.sha256(index.read_bytes()).hexdigest() != pinned[index.parent.name]:
        bad.append(str(index))
        continue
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
