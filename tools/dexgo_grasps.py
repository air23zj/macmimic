# SPDX-License-Identifier: Apache-2.0
"""Generate DexGO's grasp library (supermimic_mlx.dex.dexgo.grasps): every family's candidates for every object of the
split, physics-checked in batched worlds, the accepted grasps saved one npz per object under <out>/<split>/ (rewritten:
object files of an earlier run are removed), and a report <out>/report.json (counts per object and type, yield by length
and CoM offset, objects below the gate's minimum counts, the pinch / envelop pair statistics of this run's grasps, both
same-end and any-end, candidates per second). Objects are spread over --workers processes, each with its own DexGoEnv of
--worlds worlds.

    uv run python tools/dexgo_grasps.py --split all --workers 12 --out data/dexgo/grasps
    uv run python tools/dexgo_grasps.py --split train --limit 3 --sample 0.15 --workers 1 --worlds 64   # smoke
    uv run python tools/dexgo_grasps.py --split train --oids 59,29,77 --sample 0.15 --workers 1 --worlds 64
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from supermimic_mlx.dex.dexgo import grasps as G
from supermimic_mlx.dex.dexgo.env import DexGoEnv
from supermimic_mlx.dex.dexgo.objects import test_objects, train_objects

LENGTH_BINS = (0.10, 0.15, 0.20, 0.25, 0.32)
COM_BINS = (0.0, 0.08, 0.16, 0.25)  # |com_frac - 0.5|
MIN_PINCH, MIN_ENVELOP = 8, 32  # Task 5's gate: grasps of each type per object

_ENV = None


def _init(objects, worlds, threads):
    global _ENV
    _ENV = DexGoEnv(worlds, objects, seed=0, nthread=threads, randomize=False)


def _work(job):
    """Check one object's candidates (all families in one list: one partly filled chunk per object)."""
    p, sample, seed = job
    t0 = time.time()
    cands = []
    for fam in G.PRESHAPES:
        cs = G.candidates(p, fam, seed=seed)
        if sample < 1.0:
            rng = np.random.default_rng([seed, p.oid, len(cands)])
            keep = rng.random(len(cs)) < sample
            cs = [c for c, k in zip(cs, keep) if k]
        cands += cs
    r = G.run_check(_ENV, p, cands)
    grasps = [
        G.Grasp(c.oid, G.PRESHAPES[c.family].type, c.family, c.axial, c.azimuth, r["object_in_wrist"][i].copy(),
                r["finger_q"][i].copy(), r["finger_cmd"][i].copy())
        for i, c in enumerate(cands) if r["accepted"][i]
    ]  # fmt: skip
    fams = np.array([c.family for c in cands])
    per = {
        f: {"candidates": int((fams == f).sum()), "accepted": int(r["accepted"][fams == f].sum())} for f in G.PRESHAPES
    }
    return p, grasps, per, time.time() - t0


def _yield_by(rows, key, bins):
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = [r for r in rows if lo <= key(r) < hi + (1e-9 if hi == bins[-1] else 0)]
        entry = {"objects": len(sel)}
        for t in G.TYPES:
            cand = sum(r["families"][f]["candidates"] for r in sel for f in G.PRESHAPES if G.PRESHAPES[f].type == t)
            acc = sum(r["families"][f]["accepted"] for r in sel for f in G.PRESHAPES if G.PRESHAPES[f].type == t)
            entry[f"{t}_yield"] = acc / cand if cand else None
        out[f"{lo:.2f}-{hi:.2f}"] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("train", "test", "all"), default="all")
    ap.add_argument("--workers", type=int, default=1, help="processes, one DexGoEnv each")
    ap.add_argument("--worlds", type=int, default=256, help="worlds per process")
    ap.add_argument("--threads", type=int, default=1, help="simulation threads per process")
    ap.add_argument("--out", default="data/dexgo/grasps")
    ap.add_argument("--limit", type=int, default=0, help="only the first N objects of each split")
    ap.add_argument("--oids", default="", help="only these comma-separated object ids (of each split)")
    ap.add_argument("--sample", type=float, default=1.0, help="check a seeded random share of the candidates")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    splits = {"train": train_objects(), "test": test_objects()}
    if a.split != "all":
        splits = {a.split: splits[a.split]}
    if a.oids:
        keep = {int(x) for x in a.oids.split(",")}
        splits = {s: [p for p in objs if p.oid in keep] for s, objs in splits.items()}
    if a.limit:
        splits = {s: objs[: a.limit] for s, objs in splits.items()}
    objects = [p for objs in splits.values() for p in objs]
    out = Path(a.out)
    jobs = [(p, a.sample, a.seed) for p in objects]
    print(f"{len(objects)} objects, {a.workers} workers x {a.worlds} worlds x {a.threads} threads", flush=True)

    t0 = time.time()
    results = {s: [] for s in splits}
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(objects, a.worlds, a.threads)) as pool:
        for k, (p, grasps, per, dt) in enumerate(pool.imap_unordered(_work, jobs), 1):
            results[p.split].append((p, grasps, per, dt))
            n_c = sum(v["candidates"] for v in per.values())
            n_p = sum(g.type == "pinch" for g in grasps)
            print(f"[{k}/{len(jobs)}] {p.split} {p.oid:3d}: {n_c} candidates, {n_p} pinch, {len(grasps) - n_p} envelop "
                  f"({dt:.1f} s, {n_c / dt:.1f} cand/s)", flush=True)  # fmt: skip
    wall = time.time() - t0

    report = {"wall_s": wall, "workers": a.workers, "worlds": a.worlds, "threads": a.threads, "sample": a.sample,
              "seed": a.seed, "splits": {}}  # fmt: skip
    total_c = 0
    for s, res in results.items():
        res.sort(key=lambda x: x[0].oid)
        G.save_library(out / s, [g for _, gs, _, _ in res for g in gs])
        rows = []
        for p, gs, per, dt in res:
            rows.append({"oid": p.oid, "section": p.section, "length": p.length, "width": p.width, "taper": p.taper,
                         "bulge": p.bulge, "mass": p.mass, "friction": p.friction, "com_frac": p.com_frac,
                         "pinch": sum(g.type == "pinch" for g in gs), "envelop": sum(g.type == "envelop" for g in gs),
                         "families": per, "seconds": dt})  # fmt: skip
        n_c = sum(v["candidates"] for r in rows for v in r["families"].values())
        total_c += n_c
        lib = {p.oid: gs for p, gs, _, _ in res}  # this run's grasps (not whatever else is in the directory)
        short = [r["oid"] for r in rows if r["pinch"] < MIN_PINCH or r["envelop"] < MIN_ENVELOP]
        report["splits"][s] = {
            "objects": rows, "candidates": n_c,
            "accepted": {f: sum(r["families"][f]["accepted"] for r in rows) for f in G.PRESHAPES},
            "yield": {f: (sum(r["families"][f]["accepted"] for r in rows) / max(1, sum(r["families"][f]["candidates"] for r in rows)))
                      for f in G.PRESHAPES},
            "yield_by_length": _yield_by(rows, lambda r: r["length"], LENGTH_BINS),
            "yield_by_com_offset": _yield_by(rows, lambda r: abs(r["com_frac"] - 0.5), COM_BINS),
            f"objects_below_{MIN_PINCH}_pinch_or_{MIN_ENVELOP}_envelop": short,
            "pair_stats": G.pair_stats(lib),
        }  # fmt: skip
    report["candidates"] = total_c
    report["candidates_per_s"] = total_c / wall
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))

    print(f"\n{total_c} candidates in {wall:.0f} s ({total_c / wall:.1f} candidates/s)")
    for s, rep in report["splits"].items():
        y = " ".join(f"{f} {v:.2f}" for f, v in rep["yield"].items())
        ps = rep["pair_stats"]
        print(f"{s}: yield {y}")
        n_short = len(rep[f"objects_below_{MIN_PINCH}_pinch_or_{MIN_ENVELOP}_envelop"])
        print(
            f"{s}: {n_short} of {len(rep['objects'])} objects below {MIN_PINCH} pinch or {MIN_ENVELOP} envelop grasps"
        )
        for name, st in (("same end", ps), ("any end", ps["any_end"])):
            if st.get("pairs"):
                print(f"{s}: {st['pairs']} pinch/envelop pairs ({name}): rotation mean {st['rotation_mean']:.1f} max "
                      f"{st['rotation_max']:.1f} (nearest {st['rotation_nearest_mean']:.1f}) deg, finger change mean "
                      f"{st['finger_mean']:.1f} max {st['finger_max']:.1f} deg")  # fmt: skip
    print(f"report: {out / 'report.json'}")


if __name__ == "__main__":
    main()
