"""Checkpoints: nested dicts of MLX arrays in one safetensors file (<path>.safetensors, keys joined with '/'), plus the
JSON-serializable 'meta' entry in <path>.json. Writes are atomic (temporary file + rename)."""

from __future__ import annotations

import csv
import glob
import json
import os
import re

import mlx.core as mx

_CKPT_RE = re.compile(r"ckpt_(\d{6})\.safetensors$")  # not the .tmp. file of a write


def checkpoint_paths(run_dir: str) -> list[str]:
    """A run's finished policy checkpoints (ckpt_NNNNNN.safetensors, not the temporary file of a write in progress)."""
    return sorted(p for p in glob.glob(os.path.join(run_dir, "ckpt_*.safetensors")) if _CKPT_RE.search(os.path.basename(p)))


def evaluated_scores(run_dir: str, eval_file: str = "eval.csv") -> dict[int, tuple[float, float]]:
    """{iteration: (failed clips, normalized return)} from a run's evaluation results (python -m supermimic_mlx.evaluate)."""
    path = os.path.join(run_dir, eval_file)
    out: dict[int, tuple[float, float]] = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                out[int(row["iteration"])] = (float(row["n_failed"]), float(row["norm_return"]))
            except (KeyError, TypeError, ValueError):  # a line being appended
                continue
    return out


def prune_checkpoints(run_dir: str, eval_file: str = "eval.csv", strict_best: bool = True) -> list[str]:
    """Delete the weights of a run's policy checkpoints except the newest, the best evaluated ones and any not yet
    evaluated. Two bests are kept: by the strict target's order (fewest failed clips, then highest normalized return)
    and by return alone (what tools/hillclimb.sh reports); ties go to the later checkpoint. strict_best=False keeps only
    the best by return (the hand tasks, where "failed" counts drops and an idle policy drops nothing). Each checkpoint's
    metadata (.json) and evaluation results stay, so eval.csv and tools/time_to_target.py still cover every checkpoint.
    Returns the deleted paths."""
    found = {int(_CKPT_RE.search(os.path.basename(p)).group(1)): p for p in checkpoint_paths(run_dir)}
    if len(found) <= 1:
        return []
    scores = evaluated_scores(run_dir, eval_file)
    keep = {max(found)} | {it for it in found if it not in scores}
    evaluated = [it for it in found if it in scores]
    if evaluated and strict_best:
        keep.add(min(evaluated, key=lambda it: (scores[it][0], -scores[it][1], -it)))
    if evaluated:
        keep.add(min(evaluated, key=lambda it: (-scores[it][1], -it)))
    deleted = []
    for it, p in sorted(found.items()):
        if it in keep:
            continue
        try:
            os.remove(p)
            deleted.append(p)
        except FileNotFoundError:  # pruned concurrently (training and the evaluator both prune)
            pass
    return deleted


def _flatten(tree: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in tree.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "/"))
        else:
            out[key] = v
    return out


def save_tree(path: str, tree: dict) -> None:
    tree = dict(tree)
    meta = tree.pop("meta", {})
    arrays = _flatten(tree)
    mx.save_safetensors(path + ".tmp.safetensors", arrays)
    os.replace(path + ".tmp.safetensors", path + ".safetensors")
    with open(path + ".tmp.json", "w") as f:
        json.dump(meta, f)
    os.replace(path + ".tmp.json", path + ".json")


def load_tree(path: str) -> dict:
    """{top-level key: {rest of the key: array}} (the policy / model dicts keep their dotted parameter paths)."""
    path = path.removesuffix(".safetensors")
    out: dict = {}
    for k, v in mx.load(path + ".safetensors").items():
        parts = k.split("/")
        d = out
        for p in parts[:-2] if len(parts) > 2 else parts[:-1]:
            d = d.setdefault(p, {})
        if len(parts) > 2:
            d.setdefault(parts[-2], {})[parts[-1]] = v
        else:
            d[parts[-1]] = v
    with open(path + ".json") as f:
        out["meta"] = json.load(f)
    return out
