"""Digest of a training run, to compare two runs bit for bit: python tools/train_digest.py RUN_DIR prints
{"ckpt": <sha256>, "log": <sha256>}.

ckpt: the newest policy checkpoint's arrays (every array, keys sorted: key, dtype, shape, raw bytes).
log: train_log.csv's fields per iteration, without the columns that measure time (wall_h, it_per_s, ms_*)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from supermimic_mlx.checkpoint import checkpoint_paths  # noqa: E402

TIME_COLUMNS = {"wall_h", "it_per_s"}


def _is_time(col: str) -> bool:
    return col in TIME_COLUMNS or col.startswith("ms_")


def digest(run_dir: str) -> dict:
    paths = checkpoint_paths(run_dir)
    if not paths:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    h = hashlib.sha256()
    arrays = mx.load(paths[-1])
    for key in sorted(arrays):
        a = np.array(arrays[key].astype(mx.float32) if arrays[key].dtype == mx.bfloat16 else arrays[key])
        h.update(f"{key}|{arrays[key].dtype}|{a.shape}|".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    g = hashlib.sha256()
    with open(os.path.join(run_dir, "train_log.csv")) as f:
        rows = list(csv.reader(f))
    keep = [i for i, c in enumerate(rows[0]) if not _is_time(c)]
    for row in rows:
        g.update(",".join(row[i] for i in keep).encode() + b"\n")
    return {"ckpt": h.hexdigest(), "log": g.hexdigest()}


if __name__ == "__main__":
    print(json.dumps(digest(sys.argv[1])))
