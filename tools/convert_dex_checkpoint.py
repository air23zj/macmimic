"""Convert a released Dex-Supermimic checkpoint's actor to an .npz this port reads (setup-time, for local checks).

Reads the PyTorch checkpoint with the Dex-Supermimic environment's python (torch is not a dependency of this repo)
and writes the actor's layers, its input normalizer and the checkpoint's stored training config. The weights stay
local (data/ is git-ignored): they are not redistributed.

    data/third_party/dex-supermimic/.venv/bin/python tools/convert_dex_checkpoint.py <model.pt> [--out data/dex/upstream]
"""

import argparse
import json
import os

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dex", "upstream"))
a = p.parse_args()
s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
actor = {k: v.numpy() for k, v in s["modules"]["actor"].items()}
layers = sorted({int(k.split(".")[1]) for k in actor if k.startswith("net.")})
out = {f"layer{i}_weight": actor[f"net.{n}.weight"] for i, n in enumerate(layers)}
out |= {f"layer{i}_bias": actor[f"net.{n}.bias"] for i, n in enumerate(layers)}
out |= {"norm_mean": actor["norm.mean"], "norm_var": actor["norm.var"], "norm_count": np.array(float(actor["norm.count"]))}
cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in s["config"].items() if isinstance(v, (int, float, str, bool, tuple, type(None)))}
meta = dict(config=cfg, iteration=int(s["iteration"]), sim_steps=int(s.get("sim_steps", 0)), joint_names=list(s["joint_names"]),
            context_names=list(s.get("context_names", [])), source=os.path.basename(a.ckpt))  # fmt: skip
os.makedirs(a.out, exist_ok=True)
name = os.path.splitext(os.path.basename(a.ckpt))[0]
np.savez(os.path.join(a.out, f"{name}_actor.npz"), meta=json.dumps(meta), **out)
print(f"wrote {name}_actor.npz: layers {[out[f'layer{i}_weight'].shape for i in range(len(layers))]}, iteration {meta['iteration']}, task {cfg.get('task')}")
