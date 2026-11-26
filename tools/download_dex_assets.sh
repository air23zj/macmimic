#!/bin/bash
# Download the Wuji hand assets for the Dex-Supermimic port (supermimic_mlx.dex) into data/dex/, at pinned commits:
#   data/dex/wuji-description/   Wuji Hand 1 / Hand 2 MJCF and meshes (MIT, Copyright (c) 2025 Wuji Technology)
#   data/dex/wuji-mjlab/         Wuji's task assets: in-hand cube, pen, the reorient calibration jig (Apache-2.0,
#                                Copyright 2026 Wuji Technology Co., Ltd.; LICENSE and NOTICE alongside)
set -euo pipefail
cd "$(dirname "$0")/.."
WUJI_DESCRIPTION=829c9aa27cb12c3a49d5b8d63c9869dd8f656702  # wuji-mjlab's submodule pointer at the commit below
WUJI_MJLAB=5fcc7118b3c49ecae160802544791f1488badb14
OUT=data/dex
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
