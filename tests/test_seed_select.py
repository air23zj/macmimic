"""Tests for tools/seed_select.py on a synthetic metadata table (invented clip names)."""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import seed_select as ss  # noqa: E402

AMP = ["flop_R_001__A800_M", "flop_R_001__A801", "flop_R_001__A801_M", "flop_R_001__A802", "flop_R_001__A802_M"]


def row(name, frames=1200, category="Locomotion", props="0", body="standing", descs=("a person moves",), mirror=None):
    d = {
        "move_name": name,
        "filename": name + ".bvh",
        "move_duration_frames": str(frames),
        "package": "p",
        "category": category,
        "is_mirror": str(name.endswith("_M")),
        "move_g1_mujoco_path": f"g1/csv/20250101/{name}.csv",
        "take_name": name.removesuffix("_M"),
        "content_body_position": body,
        "content_props": props,
    }
    for i in range(4):
        d[f"content_natural_desc_{i + 1}"] = descs[i] if i < len(descs) else ""
    return d


def pair(name, **kw):
    return [row(name, **kw), row(name + "_M", **kw)]


def names(rows):
    return {r["move_name"] for r in rows}


def run_filters(rows, removed=frozenset()):
    kept, counts = ss.filter_rows(rows, removed)
    return names(kept), counts


def test_removed_list_excludes_group():
    rows = pair("alpha_001__A001") + pair("beta_001__A002")
    kept, counts = run_filters(rows, removed={"alpha_001__A001"})
    assert kept == {"beta_001__A002", "beta_001__A002_M"}  # mirror partner goes with it
    assert counts["removed_list"] == 1 and counts["mirror_partner"] == 1


@pytest.mark.parametrize("word", ["convulsing", "seizure", "spasm", "twitch", "shaking"])
def test_shaking_words_in_name_or_description(word):
    rows = pair(f"x_{word}_001__A001") + pair("y_001__A002", descs=(f"person has a {word.upper()}",)) + pair("ok__A3")
    kept, counts = run_filters(rows)
    assert kept == {"ok__A3", "ok__A3_M"}
    assert counts["shaking_words"] == 4


def test_props_nonzero_excluded_and_zero_forms_kept():
    rows = pair("a__A1", props="2") + pair("b__A2", props="0") + pair("c__A3", props="") + pair("d__A4", props="0.0")
    kept, counts = run_filters(rows)
    assert kept == names(pair("b__A2") + pair("c__A3") + pair("d__A4"))
    assert counts["props"] == 2


@pytest.mark.parametrize("cat", ["Environments", "Object Interaction", "Object Manipulation"])
def test_excluded_categories(cat):
    kept, counts = run_filters(pair("a__A1", category=cat) + pair("b__A2"))
    assert kept == names(pair("b__A2"))
    assert counts["category"] == 2


def test_name_stems_are_substrings_with_allow_list():
    bad = ["climb_stairs_001__A1", "walk_upstairs__A2", "downstairs_01__A3", "staircase_02__A4", "tabletop_wipe__A5",
           "boxes2_carry__A6", "SitChair__A7", "ladder_up__A8", "wall_push__A9"]  # fmt: skip
    good = [
        "boxing_jab_001__A10",
        "boxer_stance__A11",
        "stable_stand__A12",
        "comfortable_sit__A13",
        "walk_forward__A14",
    ]
    kept, counts = run_filters([r for n in bad + good for r in pair(n)])
    assert kept == names([r for n in good for r in pair(n)])
    assert counts["name_words"] == len(bad) * 2
    assert counts["stem:stair"] == 8 and counts["stem:box"] == 2 and counts["stem:chair"] == 2
    assert counts["allowed:name"] == 8
    # an allow-listed word does not hide a real stem elsewhere in the name
    assert run_filters(pair("boxing_on_stairs__A1"))[0] == set()


def test_floor_detection():
    assert ss.is_floor(row("a", body="Sitting on floor"))
    assert ss.is_floor(row("a", body="crawling"))
    assert ss.is_floor(row("a", descs=("person gets up from the ground",)))
    assert ss.is_floor(row("a", descs=("x", "x", "x", "they roll over")))
    assert ss.is_floor(row("a", descs=("lies down",)))
    assert ss.is_floor(row("a", descs=("a fall",)))
    assert not ss.is_floor(row("a", descs=("walks forward", "stands")))


def test_csv_rel_path_variants():
    assert ss.csv_rel_path({"move_g1_mujoco_path": "g1/csv/2025/a.csv"}) == "g1/csv/2025/a.csv"
    assert ss.csv_rel_path({"move_g1_mujoco_path": "data/bones_seed/g1/csv/2025/a.csv"}) == "g1/csv/2025/a.csv"
    assert ss.csv_rel_path({"move_g1_mujoco_path": "./g1/csv/2025/a.csv"}) == "g1/csv/2025/a.csv"


def corpus(n=60):
    rows = []
    for i in range(n):
        rows += pair(f"clip{i:03d}__A{i:03d}", frames=1200)  # 10 s each, 20 s per group
    rows += pair("crawl_001__A900", body="crawling", frames=1200)
    rows += pair("getup_001__A901", descs=("get up from lying",), frames=1200)
    for n in AMP:
        rows.append(row(n, frames=1200))
    return rows


def select(rows, hours=(0.1, 0.3), seed=0, trims=None):
    return ss.select(rows, hours, seed, frozenset(), trims, AMP)


def test_nesting_floor_and_amp_always_in():
    res = select(corpus())
    small, big = res.lists[0.1], res.lists[0.3]
    assert set(small) < set(big)
    for lst in (small, big):
        have = {Path(p).stem for p in lst}
        assert set(AMP) <= have
        assert {"crawl_001__A900", "crawl_001__A900_M", "getup_001__A901", "getup_001__A901_M"} <= have
    assert res.hours[0.1] >= 0.1 and res.hours[0.3] >= 0.3
    assert res.hours[0.1] < 0.1 + 0.02  # only the last group may overshoot


def test_mirror_groups_stay_together():
    res = select(corpus())
    for lst in res.lists.values():
        have = {Path(p).stem for p in lst}
        for n in have:
            if n.startswith("clip"):
                assert n.removesuffix("_M") in have and n.removesuffix("_M") + "_M" in have


def test_deterministic_and_seed_changes_order():
    a, b = select(corpus()), select(corpus())
    assert a.lists == b.lists
    assert select(corpus(), seed=1).lists[0.1] != a.lists[0.1]


def test_lists_sorted_relative_paths():
    for lst in select(corpus()).lists.values():
        assert lst == sorted(lst) and all(p.startswith("g1/csv/") and p.endswith(".csv") for p in lst)


def test_floor_exceeds_target_reported():
    res = select(corpus(), hours=(0.001, 0.01))
    assert res.floor_exceeds == [0.001, 0.01]  # floor alone is larger than both targets
    assert {"crawl_001__A900"} <= {Path(p).stem for p in res.lists[0.001]}


def test_trims_applied():
    rows = pair("t_001__A1", frames=1200)
    trims = {"t_001__A1": (120, 359), "t_001__A1_M": (0, 119)}  # 240 and 120 frames, inclusive
    res = ss.select(rows, (1.0,), 0, frozenset(), trims)
    assert res.hours[1.0] == pytest.approx(360 / 120 / 3600)
    res2 = ss.select(rows, (1.0,), 0, frozenset(), None)
    assert res2.hours[1.0] == pytest.approx(2400 / 120 / 3600)


def test_missing_amp_warns(capsys):
    res = select(pair("only__A1"))
    assert len(res.missing_amp) == 5


def test_load_metadata_prefers_highest_csv(tmp_path):
    md = tmp_path / "metadata"
    md.mkdir()
    for v, name in ((1, "old"), (2, "new")):
        with open(md / f"seed_metadata_v00{v}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row("x")))
            w.writeheader()
            w.writerow(row(name))
    rows = ss.load_metadata(tmp_path)
    assert names(rows) == {"new"}


def test_load_metadata_missing_is_clear_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        ss.load_metadata(tmp_path)
    assert "metadata" in str(e.value)


def write_upstream(data, removed=("clip001__A001",), amp=AMP):
    up = data / ss.UPSTREAM
    up.mkdir(parents=True, exist_ok=True)
    with open(up / ss.REMOVED_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bones_seed_motion", "reason", "dataset", "mirrored", "duration_s"])
        w.writerows([n, "shaking", "d", "false", "1.0"] for n in removed)
    (up / ss.AMP_FILE).write_text(f'"""Synthetic config."""\nX = 1\nREFERENCE_CLIPS = {tuple(amp)!r}\n')


def test_load_upstream_lists(tmp_path):
    write_upstream(tmp_path)
    assert ss.load_removed(tmp_path) == frozenset({"clip001__A001"})
    assert ss.load_amp_takes(tmp_path) == tuple(AMP)


def test_missing_upstream_lists_are_a_clear_error(tmp_path):
    for load in (ss.load_removed, ss.load_amp_takes):
        with pytest.raises(SystemExit) as e:
            load(tmp_path)
        assert "seed_gpc_lists.sh" in str(e.value)
    up = tmp_path / ss.UPSTREAM
    up.mkdir()
    (up / ss.AMP_FILE).write_text("OTHER = ('a',)\n")
    with pytest.raises(SystemExit) as e:
        ss.load_amp_takes(tmp_path)
    assert "REFERENCE_CLIPS" in str(e.value)


def test_main_end_to_end_stdout_has_no_names(tmp_path, capsys):
    write_upstream(tmp_path)
    md = tmp_path / "metadata"
    md.mkdir()
    with open(md / "seed_metadata_v001.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row("x")))
        w.writeheader()
        w.writerows(corpus())
    out = tmp_path / "lists"
    ss.main(["--data", str(tmp_path), "--hours", "0.1", "0.3", "--out", str(out)])
    text = capsys.readouterr().out
    assert "clip0" not in text and "Locomotion" not in text and "flop" not in text
    assert (out / "0.1h.txt").exists() and (out / "0.3h.txt").exists()
    small = {Path(q).stem for q in (out / "0.1h.txt").read_text().split()}
    assert set(AMP) <= small  # main reads the takes from the upstream config
    big = {Path(q).stem for q in (out / "0.3h.txt").read_text().split()}
    assert "clip001__A001" not in big and "clip001__A001_M" not in big  # and the removed list
    report = (out / "report.txt").read_text()
    assert "Locomotion" in report  # category counts are local-only
    assert "untrimmed" in report


def test_csv_preferred_over_parquet_when_both_present(tmp_path):
    md = tmp_path / "metadata"
    md.mkdir()
    (md / "seed_metadata_v004.parquet").write_bytes(b"not a parquet file")
    with open(md / "seed_metadata_v004.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row("x")))
        w.writeheader()
        w.writerow(row("from_csv"))
    assert names(ss.load_metadata(tmp_path)) == {"from_csv"}
