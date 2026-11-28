#!/usr/bin/env python
"""Select nested BONES-SEED clip lists (2 h and 7 h of motion by default) from the corpus metadata table.

Reads data/bones_seed/metadata/seed_metadata_v00N.{parquet,csv} (highest N; the CSV when present, else parquet via pandas), applies the
filters below, then fills nested subsets: floor / get-up / crawl mirror groups and the five get-down AMP takes are in
every subset, the remaining mirror groups follow in a seeded shuffle. Writes one clip per line (the clip's CSV path
relative to data/bones_seed/) to {out}/{hours}h.txt and a local report to {out}/report.txt. Only aggregates go to
stdout: the licence makes clip names and the taxonomy confidential.

The removed-clip list tools/data/removed-shaking-motions.csv is from super-gpc (DollhouseRobotics/super-gpc,
docs/removed-shaking-motions.csv, Apache-2.0).

Usage: python tools/seed_select.py [--data data/bones_seed] [--hours 2 7] [--seed 0] [--out data/bones_seed/lists]
"""

import argparse
import csv
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HZ = 120  # BONES-SEED source frame rate
REMOVED_CSV = Path(__file__).resolve().parent / "data" / "removed-shaking-motions.csv"
AMP_TAKES = (
    "flop_R_001__A800_M",
    "flop_R_001__A801",
    "flop_R_001__A801_M",
    "flop_R_001__A802",
    "flop_R_001__A802_M",
)
SHAKING = ("convulsing", "seizure", "spasm", "twitch", "shaking")
BAD_CATEGORIES = {"environments", "object interaction", "object manipulation"}
NAME_STEMS = ("stair", "chair", "box", "ladder", "table", "wall")  # substrings of the lowercased name
# Words that contain a stem but are flat-floor motions (removed from the name before the stem check).
NAME_ALLOW = ("boxing", "boxer", "stable", "comfortable", "vegetable", "notable", "portable", "inevitable")
FLOOR_BODY = re.compile(r"floor|crawl", re.I)
FLOOR_DESC = re.compile(r"\b(get(s|ting)? up|lie|lies|lying|roll(s|ed|ing)?|fall(s|ing)?)\b", re.I)
ZERO_PROPS = {"", "0", "0.0", "nan", "none", "false"}
RULES = ("removed_list", "shaking_words", "props", "category", "name_words", "mirror_partner")


def group_key(name):
    return name.removesuffix("_M")


def csv_rel_path(r):
    """The clip's CSV path relative to data/bones_seed/ (Task 5 may correct this on the real table)."""
    p = str(r["move_g1_mujoco_path"]).strip().removeprefix("./")
    for prefix in ("data/bones_seed/", "bones_seed/"):
        if p.startswith(prefix):
            p = p[len(prefix) :]
    return p


def descriptions(r):
    return " ".join(str(r.get(f"content_natural_desc_{i}") or "") for i in range(1, 5))


def is_floor(r):
    return bool(FLOOR_BODY.search(str(r.get("content_body_position") or ""))) or bool(
        FLOOR_DESC.search(descriptions(r))
    )


def name_stem_hit(name):
    """(stem the name matches or None, whether an allow-listed word kept a name that contains a stem)."""
    low = name.lower()
    stripped = low
    for w in NAME_ALLOW:
        stripped = stripped.replace(w, "")
    hit = next((st for st in NAME_STEMS if st in stripped), None)
    allowed = hit is None and any(st in low for st in NAME_STEMS)
    return hit, allowed


def first_failed_rule(r, removed, counts=None):
    name = r["move_name"]
    text = (name + " " + descriptions(r)).lower()
    if name in removed:
        return "removed_list"
    if any(w in text for w in SHAKING):
        return "shaking_words"
    if str(r.get("content_props") or "").strip().lower() not in ZERO_PROPS:
        return "props"
    if str(r.get("category") or "").strip().lower() in BAD_CATEGORIES:
        return "category"
    hit, allowed = name_stem_hit(name)
    if counts is not None:
        counts["allowed:name"] += allowed
        if hit:
            counts["stem:" + hit] += 1
    if hit:
        return "name_words"
    return None


def filter_rows(rows, removed):
    """Return (kept rows, per-rule counts). A mirror group with any failing member is dropped whole."""
    counts = Counter({k: 0 for k in RULES})
    failed = {}
    for r in rows:
        rule = first_failed_rule(r, removed, counts)
        if rule:
            failed[r["move_name"]] = rule
            counts[rule] += 1
    bad_groups = {group_key(n) for n in failed}
    kept = []
    for r in rows:
        if r["move_name"] in failed:
            continue
        if group_key(r["move_name"]) in bad_groups:
            counts["mirror_partner"] += 1
            continue
        kept.append(r)
    return kept, counts


def kept_frames(r, trims):
    n = int(float(r["move_duration_frames"]))
    if trims and r["move_name"] in trims:
        a, b = trims[r["move_name"]]
        return max(0, min(b, n - 1) - max(a, 0) + 1)
    return n


@dataclass
class Selection:
    lists: dict
    hours: dict
    floor_hours: float
    floor_exceeds: list
    missing_amp: list
    counts: Counter
    category_counts: dict
    n_kept: int
    n_total: int


def select(rows, hours, seed, removed, trims=None):
    kept, counts = filter_rows(rows, removed)
    by_name = {r["move_name"]: r for r in rows}
    missing_amp = [n for n in AMP_TAKES if n not in by_name]
    amp = [n for n in AMP_TAKES if n in by_name]
    groups = {}
    for r in kept:
        groups.setdefault(group_key(r["move_name"]), []).append(r)
    forced = {}  # name -> row; the AMP takes enter as individual clips (not always both halves of a mirror group)
    for k, g in groups.items():
        if any(is_floor(r) for r in g):
            forced.update({r["move_name"]: r for r in g})
    forced.update({n: by_name[n] for n in amp})
    rest = sorted(k for k, g in groups.items() if not any(r["move_name"] in forced for r in g))
    random.Random(seed).shuffle(rest)

    def hrs(rs):
        return sum(kept_frames(r, trims) for r in rs) / HZ / 3600

    chosen = dict(forced)
    total = hrs(chosen.values())
    floor_hours = total
    it = iter(rest)
    lists, hours_out, exceeds = {}, {}, []
    for target in sorted(hours):
        if floor_hours > target:
            exceeds.append(target)
        while total < target:
            k = next(it, None)
            if k is None:
                break
            for r in groups[k]:
                chosen[r["move_name"]] = r
            total += hrs(groups[k])
        lists[target] = sorted(csv_rel_path(r) for r in chosen.values())
        hours_out[target] = total
    cats = Counter(r.get("category", "") for r in kept)
    return Selection(lists, hours_out, floor_hours, exceeds, missing_amp, counts, dict(cats), len(kept), len(rows))


def load_removed(path=REMOVED_CSV):
    with open(path, newline="", encoding="utf-8") as f:
        return frozenset(r["bones_seed_motion"] for r in csv.DictReader(f))


def load_trims(data):
    p = Path(data) / "tpose_trims" / "bones_seed_tpose_trims.csv"
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        return {r["motion"]: (int(r["keep_start_frame"]), int(r["keep_end_frame"])) for r in csv.DictReader(f)}


def load_metadata(data):
    md = Path(data) / "metadata"
    found = sorted(md.glob("seed_metadata_v*.*")) if md.is_dir() else []
    versions = {}
    for p in found:
        m = re.fullmatch(r"seed_metadata_v(\d+)\.(parquet|csv)", p.name)
        if m:
            versions.setdefault(int(m.group(1)), {})[m.group(2)] = p
    if not versions:
        raise SystemExit(
            f"no metadata found under {md} (expected seed_metadata_v00N.csv, or .parquet with pandas installed); fetch it first"
        )
    best = versions[max(versions)]
    if "csv" not in best:  # parquet only when no CSV is present (the dataset ships both)
        try:
            import pandas as pd

            return pd.read_parquet(best["parquet"]).astype(object).to_dict("records")
        except Exception as e:
            raise SystemExit(f"only {best['parquet']} found and it cannot be read ({e}); install pandas and pyarrow")
    with open(best["csv"], newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt_h(h):
    return f"{h:g}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/bones_seed")
    ap.add_argument("--hours", type=float, nargs="+", default=[2, 7])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/bones_seed/lists")
    a = ap.parse_args(argv)
    rows = load_metadata(a.data)
    trims = load_trims(a.data)
    sel = select(rows, a.hours, a.seed, load_removed(), trims)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for h, lst in sel.lists.items():
        (out / f"{fmt_h(h)}h.txt").write_text("".join(p + "\n" for p in lst), encoding="utf-8")
    basis = "T-pose trimmed (kept frames)" if trims else "untrimmed (no tpose_trims manifest found)"
    lines = [
        f"durations: {basis}",
        f"seed: {a.seed}",
        f"clips in metadata: {sel.n_total}",
        f"clips after filters: {sel.n_kept}",
    ]
    lines += [f"filter {k}: {sel.counts[k]}" for k in RULES]
    lines += [f"name stem {st}: excluded {sel.counts['stem:' + st]}" for st in NAME_STEMS]
    lines.append(f"names kept by the allow-list ({', '.join(NAME_ALLOW)}): {sel.counts['allowed:name']}")
    lines.append(f"floor / get-up / crawl + AMP hours: {sel.floor_hours:.3f}")
    for h in sorted(sel.lists):
        share = sel.floor_hours / sel.hours[h] if sel.hours[h] else 0.0
        lines.append(f"{fmt_h(h)} h list: {len(sel.lists[h])} clips, {sel.hours[h]:.3f} h, floor share {share:.3f}")
        if h in sel.floor_exceeds:
            lines.append(f"NOTE: the floor group alone exceeds the {fmt_h(h)} h target; it is included anyway")
    if sel.missing_amp:
        lines.append(f"WARNING: {len(sel.missing_amp)} of the 5 AMP get-down takes missing from the table")
    lines.append("clips per category after filters (local only, confidential):")
    lines += [f"  {c}: {n}" for c, n in sorted(sel.category_counts.items())]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"durations: {basis}; clips {sel.n_total} -> {sel.n_kept} after filters")
    print("filters: " + ", ".join(f"{k} {sel.counts[k]}" for k in RULES))
    for h in sorted(sel.lists):
        share = sel.floor_hours / sel.hours[h] if sel.hours[h] else 0.0
        print(f"{fmt_h(h)} h list: {len(sel.lists[h])} clips, {sel.hours[h]:.3f} h, floor share {share:.3f}")
        if h in sel.floor_exceeds:
            print(f"NOTE: the floor group alone exceeds the {fmt_h(h)} h target; included anyway")
    if sel.missing_amp:
        print(f"WARNING: {len(sel.missing_amp)} of the 5 AMP get-down takes missing from the table", file=sys.stderr)
    print(f"report: {out / 'report.txt'}")


if __name__ == "__main__":
    main()
