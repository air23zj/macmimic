"""GPC prior evaluator (gpc/evaluate_prior.py): a tiny prior (a 2-iteration tiny Stage 2 run, as in
tests/test_gpc_stage2.py) on a genuine GPC Stage 1 teacher at the golden run's sizes, evaluated with 2 starts x 2
samples x 3 conditions x 60 steps (push at step 20) and a short held-out rollout: the JSON and CSV with every bar key,
the same seed giving the same JSON twice, the push's velocity jump at the push step in nominal physics, and the
selection, seed-averaging and pruning rules on synthetic inputs. Every evaluator command is parsed in process first
and refused unless its protocol is tiny (no full-size protocol by accident)."""

import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / "tests" / "data" / "train_golden.json").read_text())
assert GOLDEN["args"][:2] == ["--preset", "macmimic"]
SIZE = GOLDEN["args"][2:]  # the golden run's shrunk sizes (14 iterations, the last checkpoint ckpt_000014)
TEACHER_CKPT = "ckpt_000014"
TINY = ["--d_model", "64", "--ff", "128", "--layers", "1", "--heads", "2", "--num_envs", "32", "--rollout_steps", "8",
        "--minibatch", "64", "--iterations", "2", "--ckpt_every", "1", "--sim_threads", "2"]  # fmt: skip
PROTOCOL = ["--starts", "2", "--samples", "2", "--steps", "60", "--push_step", "20", "--heldout_clips", "2",
            "--heldout_steps", "40", "--threads", "2"]  # fmt: skip
SURVIVAL = "free/upright/full/survival_rate"
FALL_STUCK = "push_2.4mps/all/full/fall_stuck_rate"
CONDITIONS = ("free", "push_2.4mps", "push_9.8mps")
DT = 0.02

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "lafan1_g1").is_dir(),
                                reason="data/lafan1_g1 is missing: run tools/download_data.sh")  # fmt: skip


def _run(*cmd, ok: bool = True) -> subprocess.CompletedProcess:
    done = subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=600)
    if ok:
        assert done.returncode == 0, done.stderr[-3000:]
    return done


def _fp(*cmd) -> str:
    from supermimic_mlx.gpc.evaluate_prior import parse_args, protocol_dict, protocol_fingerprint

    return protocol_fingerprint(protocol_dict(parse_args(["--ckpt", "x", *cmd])))


OFFICIAL_FP = _fp(*PROTOCOL)  # the tiny protocol stands in for the default one (the full-size protocol never runs here)
RUNNER = ("import sys; from supermimic_mlx.gpc import evaluate_prior as E; E.DEFAULT_PROTOCOL_FP = sys.argv[1]; "
          "E.main(sys.argv[2:])")  # fmt: skip


def _evaluate(*cmd) -> subprocess.CompletedProcess:
    """The evaluator in a subprocess whose "default protocol" is the tiny one (``OFFICIAL_FP``), after checking in
    process that the command's protocol is tiny."""
    from supermimic_mlx.gpc.evaluate_prior import parse_args

    a = parse_args(list(cmd))
    assert (a.starts, a.samples, a.heldout_clips) == (2, 2, 2) and a.steps <= 250 and a.heldout_steps <= 60, a
    done = subprocess.run([sys.executable, "-c", RUNNER, OFFICIAL_FP, *cmd], cwd=ROOT, capture_output=True, text=True,
                          timeout=600)  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    return done


@pytest.fixture(scope="module")
def teacher(tmp_path_factory):
    """A genuine GPC tracker run (the gpc_tracker preset at the golden run's sizes)."""
    d = tmp_path_factory.mktemp("teacher")
    _run("supermimic_mlx.train", "--preset", "gpc_tracker", *SIZE, "--log_dir", str(d))
    assert (d / f"{TEACHER_CKPT}.safetensors").exists()
    return d


@pytest.fixture(scope="module")
def run(teacher, tmp_path_factory):
    """A finished tiny Stage 2 run (checkpoints 1 and 2, the done file), evaluated once with --watch."""
    d = tmp_path_factory.mktemp("prior")
    _run("supermimic_mlx.gpc.stage2", "--preset", "supergpc_prior", "--teacher", str(teacher), *TINY, "--log_dir",
         str(d))  # fmt: skip
    assert (d / "done").exists()
    out = _evaluate("--run_dir", str(d), "--watch", *PROTOCOL).stdout
    return d, out


def _rows(d: Path) -> list[dict]:
    return list(csv.DictReader(open(d / "quality.csv")))


def test_watch_evaluates_a_finished_run_into_json_and_csv_with_every_bar_key(run):
    from supermimic_mlx.gpc.quality import passes_bar

    d, out = run
    rows = _rows(d)
    assert [int(r["iteration"]) for r in rows] == [1, 2]  # --watch on a finished run: every checkpoint, then exits
    assert list(rows[0]) == ["iteration", "train_wall_h", SURVIVAL, FALL_STUCK, "passes_bar", "protocol"]
    assert {r["protocol"] for r in rows} == {OFFICIAL_FP}
    for r in rows:
        it = int(r["iteration"])
        res = json.loads((d / f"ckpt_{it:06d}_quality.json").read_text())
        meta = json.loads((d / f"ckpt_{it:06d}.json").read_text())
        assert res["iteration"] == it and res["checkpoint"] == f"ckpt_{it:06d}"
        assert float(r["train_wall_h"]) == pytest.approx(meta["wall_time"] / 3600, rel=1e-4)
        # the bar: seed-averaged, from the summarize keys, in the JSON and the CSV row
        assert sorted(res["seeds"]) == ["0", "1"]
        for key in (SURVIVAL, FALL_STUCK):
            assert 0.0 <= res[key] <= 1.0
            assert res[key] == pytest.approx(np.mean([res["seeds"][s][key] for s in ("0", "1")]))
            assert float(r[key]) == pytest.approx(res[key], abs=1e-6)
        ok, values = passes_bar(res)
        assert res["passes_bar"] is ok and res["bar"] == values and int(r["passes_bar"]) == int(ok)
        for cond in CONDITIONS:
            for window in ("10s", "full"):
                for m in ("fall_stuck_rate", "ever_fallen_rate", "recovered_rate", "survival_rate"):
                    assert 0.0 <= res[f"{cond}/all/{window}/{m}"] <= 1.0
            assert res[f"{cond}/all/starts"] == 2.0 and res[f"{cond}/upright/starts"] == 2.0
            assert res[f"{cond}/all/10s/apd_pose_m"] >= 0.0 and res[f"{cond}/all/full/mean_accel_mps2"] > 0.0
        # the held-out cross-entropy of the teacher's tokens, per split
        for split in ("val", "train"):
            ce = res[f"heldout_{split}/token_cross_entropy"]
            assert 0.0 < ce < 20.0 and res[f"heldout_{split}/token_perplexity"] == pytest.approx(math.exp(ce))
            assert 0 < res[f"heldout_{split}/examples"] <= 2 * 40
            accs = [res[f"heldout_{split}/token{k}_accuracy"] for k in range(4)]
            assert all(0.0 <= x <= 1.0 for x in accs)
            assert res[f"heldout_{split}/token_accuracy"] == pytest.approx(np.mean(accs))
            assert 0.0 <= res[f"teacher_{split}/success_rate"] <= 1.0
        p = res["protocol"]
        assert (p["starts"], p["samples"], p["steps"], p["push_step"], p["pushes"], p["seeds"]) == (
            2, 2, 60, 20, [2.4, 9.8], [0, 1])  # fmt: skip
        assert p["start_clips"] == ["dance1_subject1", "jumps1_subject2"] and p["floor_starts"] == []
        assert (p["top_p"], p["temperature"]) == (0.9, 1.0)
        assert res["teacher"] == meta["teacher"]
        from supermimic_mlx.gpc.evaluate_prior import protocol_fingerprint

        assert res["protocol_fp"] == protocol_fingerprint(p) == OFFICIAL_FP
    assert out.count("[quality] it ") == 2
    # pruned after each evaluation: the newest (2) and the best by the bar stay (1 only if it beats 2: ties go to 2)
    a, b = ({k: float(r[k]) for k in ("passes_bar", FALL_STUCK, SURVIVAL)} for r in rows)
    one_best = (-a["passes_bar"], a[FALL_STUCK], -a[SURVIVAL]) < (-b["passes_bar"], b[FALL_STUCK], -b[SURVIVAL])
    assert (d / "ckpt_000001.safetensors").exists() == one_best and (d / "ckpt_000002.safetensors").exists()
    assert all((d / f"ckpt_{it:06d}{ext}").exists() for it in (1, 2) for ext in (".json", "_quality.json"))


def test_the_same_seed_gives_the_same_json(run):
    d = run[0]
    first = (d / "ckpt_000002_quality.json").read_text()
    _evaluate("--ckpt", str(d / "ckpt_000002"), *PROTOCOL)
    assert (d / "ckpt_000002_quality.json").read_text() == first
    rows = _rows(d)
    assert [int(r["iteration"]) for r in rows] == [1, 2, 2]  # --ckpt appends its row
    assert rows[2] == rows[1]


def test_the_push_adds_the_push_speed_to_the_root_velocity_at_the_push_step(run, monkeypatch):
    from supermimic_mlx import networks
    from supermimic_mlx.gpc import evaluate_prior as E
    from supermimic_mlx.gpc.stage2 import Teacher, load_teacher
    from supermimic_mlx.kinematics import Kinematics
    from supermimic_mlx.motion import MotionLib
    from supermimic_mlx.robots import g1
    from supermimic_mlx.sim import TrackingSim, XiLayout

    calls = []
    push = TrackingSim.push

    def spy(self, ids, dv_xy):
        before = self.qvel[:, :2].copy()
        push(self, ids, dv_xy)
        calls.append(dict(env=self, ep_step=self.ep_step.copy(), ids=np.array(ids), dv=np.array(dv_xy), before=before,
                          after=self.qvel[:, :2].copy()))  # fmt: skip

    monkeypatch.setattr(TrackingSim, "push", spy)
    networks.set_compute_dtype(None)
    meta, prior = E.load_prior(str(run[0] / "ckpt_000002"))
    _, ck, _ = load_teacher(meta["teacher"]["path"])
    kin = Kinematics()
    motion = MotionLib.from_dir(g1.MOTION_DIR, kin, g1.load_motion)
    layout = XiLayout()
    tea = Teacher(ck, motion, kin, layout)
    starts = E.start_clips(motion, 2)
    N, C, W = 2, 3, 4  # 2 starts x 2 samples, 3 conditions
    record, groups, floor = E.quality_rollouts(prior, tea, motion, layout, starts, N, seed=0, steps=60, push_step=20,
                                               nthread=2)  # fmt: skip
    assert len(calls) == 1
    c = calls[0]
    env = c["env"]
    assert env.eval_mode and not env.randomize and not env.reset_noise and env.N == C * W
    sl = layout.slices
    assert np.all(env.xi[:, sl["joint_offset"]] == 0) and np.all(env.xi[:, sl["com"]] == 0)  # nominal physics
    assert np.all(env.xi[:, sl["friction"]] == 1.0)
    assert np.all(c["ep_step"] == 20)  # after 20 steps, before step 20's action
    assert np.array_equal(c["ids"], np.arange(W, C * W))  # the two push conditions' worlds
    jump = c["after"] - c["before"]
    assert np.array_equal(jump[:W], np.zeros((W, 2)))  # the free worlds
    assert np.allclose(jump[W:], c["dv"], atol=1e-12)
    speed = np.linalg.norm(jump[W:], axis=-1)
    assert np.allclose(speed[:W], 2.4) and np.allclose(speed[W:], 9.8)
    dirs = jump[W:].reshape(2, W, 2) / np.array([2.4, 9.8])[:, None, None]
    assert np.allclose(dirs[0], dirs[1])  # the same angle per (start, sample) in both conditions
    # the recording: frame t is the state after step t; the pelvis's step displacement jumps by speed x dt at frame 20
    for cond, v in (("push_2.4mps", 2.4), ("push_9.8mps", 9.8)):
        xy = record[cond]["pelvis_xy"].astype(np.float64)
        accel = (xy[20] - xy[19]) - (xy[19] - xy[18])
        along = (accel * dirs[0]).sum(-1)
        assert np.all(along > 0.5 * v * DT), (cond, along)
    for cond in CONDITIONS:
        rec = record[cond]
        assert set(rec) == {"pelvis_z", "upright", "pelvis_xy", "body_world", "body_heading"}
        assert all(x.dtype == np.float32 for x in rec.values())
        B = len(g1.TRACKED_BODIES)
        assert rec["pelvis_z"].shape == rec["upright"].shape == (60, W) and rec["pelvis_xy"].shape == (60, W, 2)
        assert rec["body_world"].shape == rec["body_heading"].shape == (60, W, B, 3)
        assert np.array_equal(rec["body_world"][..., 0, :2], rec["pelvis_xy"])  # the pelvis is the root
        assert np.abs(rec["body_heading"][..., 0, :]).max() == 0.0  # relative to the pelvis
        # heading frame: a rotation about z of the world offsets (lengths and heights kept)
        rel = rec["body_world"] - rec["body_world"][..., :1, :]
        assert np.allclose(np.linalg.norm(rec["body_heading"], axis=-1), np.linalg.norm(rel, axis=-1), atol=1e-5)
        assert np.allclose(rec["body_heading"][..., 2], rel[..., 2], atol=1e-6)
    assert set(groups) == {"all", "upright", "floor"} and groups["all"].tolist() == [True, True]
    assert groups["upright"].tolist() == [True, True] and not floor.any()


def test_start_and_heldout_clip_selection():
    from supermimic_mlx.gpc.evaluate_prior import heldout_clips, spread, start_clips

    names = [f"c{i:03d}" for i in range(100)]
    assert spread(names, 32) == names[::3][:32]
    assert spread(names[:40][::-1], 32) == names[:32]  # sorted first; stride 1
    assert spread(names[:5], 32) == names[:5]

    class Lib:  # names and 50 Hz lengths: clips of more than 50 frames count
        names = ["b", "a", "d", "c", "e"]
        clip_len_np = np.array([51, 50, 200, 80, 10])

    assert start_clips(Lib, 32) == ["b", "c", "d"]
    assert start_clips(Lib, 2) == ["b", "c"]  # stride 3 // 2 = 1
    val, train = heldout_clips(Lib, np.array([0, 1]), np.array([2, 3, 4]), 32)
    assert (val, train) == (["b"], ["c", "d"])


def test_seed_average_and_bar():
    from supermimic_mlx.gpc.evaluate_prior import average_seeds

    s0 = {SURVIVAL: 0.9, FALL_STUCK: 0.2, "free/all/10s/apd_root_pairs": 4, "free/all/10s/apd_root_m": 1.0,
          "free/all/full/per_start_fall_stuck_rate": [0.0, 1.0]}  # fmt: skip
    s1 = {SURVIVAL: 1.0, FALL_STUCK: 0.0, "free/all/10s/apd_root_pairs": 2}
    avg = average_seeds([s0, s1])
    assert avg[SURVIVAL] == pytest.approx(0.95) and avg[FALL_STUCK] == pytest.approx(0.1)
    assert avg["free/all/10s/apd_root_pairs"] == pytest.approx(3.0)
    assert avg["free/all/10s/apd_root_m"] == 1.0  # over the seeds that define it
    assert "free/all/full/per_start_fall_stuck_rate" not in avg  # lists stay per seed


def test_every_selects_iteration_multiples_and_the_final():
    from supermimic_mlx.gpc.evaluate_prior import selected

    args = {"ckpt_every": 500, "iterations": 6000}
    assert [it for it in range(500, 6001, 500) if selected(it, args, 1)] == list(range(500, 6001, 500))
    assert [it for it in range(500, 6001, 500) if selected(it, args, 2)] == list(range(1000, 6001, 1000))
    assert selected(5500, {"ckpt_every": 500, "iterations": 5500}, 2)  # a run's final checkpoint
    assert not selected(500, args, 2)


def _ckpts(d: Path, its):
    for it in its:
        for ext in (".safetensors", ".json"):
            (d / f"ckpt_{it:06d}{ext}").write_text("{}")
        (d / f"ckpt_{it:06d}_quality.json").write_text("{}")


def _csv(d: Path, rows):
    """rows: (iteration, survival, stuck[, protocol]); the protocol defaults to the default fingerprint."""
    from supermimic_mlx.gpc.evaluate_prior import DEFAULT_PROTOCOL_FP

    with open(d / "quality.csv", "w") as f:
        f.write(f"iteration,train_wall_h,{SURVIVAL},{FALL_STUCK},passes_bar,protocol\n")
        for it, surv, stuck, *fp in rows:
            ok = int(surv >= 0.9 and stuck <= 0.1)
            f.write(f"{it},0.1,{surv},{stuck},{ok},{fp[0] if fp else DEFAULT_PROTOCOL_FP}\n")


def test_prune_keeps_the_newest_the_best_by_the_bar_and_every_unevaluated(tmp_path):
    from supermimic_mlx.gpc.evaluate_prior import prune

    _ckpts(tmp_path, [100, 200, 300, 400, 500, 600])
    # 300 passes (the best though 200 has a lower stuck rate); 600 is the newest; 500 was never evaluated
    _csv(tmp_path, [(100, 0.5, 0.5), (200, 0.85, 0.0), (300, 0.95, 0.05), (400, 0.95, 0.08), (600, 0.1, 0.9)])
    deleted = sorted(Path(p).name for p in prune(str(tmp_path)))
    assert deleted == ["ckpt_000100.safetensors", "ckpt_000200.safetensors", "ckpt_000400.safetensors"]
    left = sorted(p.name for p in tmp_path.glob("ckpt_*.safetensors"))
    assert left == ["ckpt_000300.safetensors", "ckpt_000500.safetensors", "ckpt_000600.safetensors"]
    assert len(list(tmp_path.glob("ckpt_*_quality.json"))) == 6 and len(list(tmp_path.glob("ckpt_??????.json"))) == 6
    # no pass: the lowest stuck rate, then the highest survival, then the later checkpoint
    d = tmp_path / "nopass"
    d.mkdir()
    _ckpts(d, [1, 2, 3, 4])
    _csv(d, [(1, 0.5, 0.2), (2, 0.6, 0.2), (3, 0.6, 0.2), (4, 0.9, 0.5)])
    assert sorted(Path(p).name for p in prune(str(d))) == ["ckpt_000001.safetensors", "ckpt_000002.safetensors"]
    # a missing bar metric (no upright start) ranks last on its key; a checkpoint whose weights are gone is skipped
    d = tmp_path / "missing"
    d.mkdir()
    _ckpts(d, [1, 2, 3, 4])
    (d / "ckpt_000004.safetensors").unlink()
    from supermimic_mlx.gpc.evaluate_prior import DEFAULT_PROTOCOL_FP as FP

    (d / "quality.csv").write_text(f"iteration,train_wall_h,{SURVIVAL},{FALL_STUCK},passes_bar,protocol\n"
                                   f"1,0.1,,0.3,0,{FP}\n2,0.1,0.2,0.3,0,{FP}\n4,0.1,1.0,0.0,1,{FP}\n")  # fmt: skip
    assert sorted(Path(p).name for p in prune(str(d))) == ["ckpt_000001.safetensors"]
    assert prune(str(d)) == []  # 2 (best of those left), 3 (newest, unevaluated)


def test_the_default_fingerprint_is_computed_from_the_default_protocol_and_ignores_clip_lists():
    from supermimic_mlx.gpc import evaluate_prior as E

    default = E.parse_args(["--ckpt", "x"])
    assert (
        E.DEFAULT_PROTOCOL_FP == E.protocol_fingerprint(E.protocol_dict(default)) and len(E.DEFAULT_PROTOCOL_FP) == 12
    )
    for flag, val in (("--steps", "999"), ("--starts", "31"), ("--samples", "7"), ("--push_step", "100"),
                      ("--seeds", "0"), ("--top_p", "0.8"), ("--temperature", "0.9"), ("--heldout_steps", "400"),
                      ("--heldout_clips", "16"), ("--pushes", "2.4")):  # fmt: skip
        other = E.parse_args(["--ckpt", "x", flag, val])
        assert E.protocol_fingerprint(E.protocol_dict(other)) != E.DEFAULT_PROTOCOL_FP, flag
    p = dict(E.protocol_dict(default), start_clips=["a"], floor_starts=[], heldout_val_clips=["b"],
             heldout_train_clips=["c"])  # fmt: skip
    assert E.protocol_fingerprint(p) == E.DEFAULT_PROTOCOL_FP  # the clip lists are not part of it
    # --every, --keep_all_ckpts, --threads and --poll do not change the protocol
    same = E.parse_args(["--run_dir", "x", "--every", "3", "--keep_all_ckpts", "--threads", "1", "--poll", "1"])
    assert E.protocol_fingerprint(E.protocol_dict(same)) == E.DEFAULT_PROTOCOL_FP


def test_only_default_protocol_rows_count_for_the_bar_the_done_set_and_pruning(tmp_path):
    from supermimic_mlx.gpc.evaluate_prior import DEFAULT_PROTOCOL_FP as FP
    from supermimic_mlx.gpc.evaluate_prior import bar_scores, prune

    _ckpts(tmp_path, [1, 2, 3])
    # 1: official, mediocre; 2: official, worse; a non-default evaluation of 2 claims a perfect pass; 3 is the newest
    _csv(tmp_path, [(1, 0.5, 0.4), (2, 0.4, 0.5), (2, 1.0, 0.0, "abcdef012345"), (3, 0.1, 0.9)])
    assert set(bar_scores(str(tmp_path))) == {1, 2, 3} and bar_scores(str(tmp_path))[2] == (False, 0.5, 0.4)
    assert bar_scores(str(tmp_path), "abcdef012345") == {2: (True, 0.0, 1.0)}  # the --watch loop's own protocol
    assert sorted(Path(p).name for p in prune(str(tmp_path))) == ["ckpt_000002.safetensors"]  # 1 is the best official
    # a checkpoint evaluated only under another protocol is unevaluated: kept
    d = tmp_path / "other"
    d.mkdir()
    _ckpts(d, [1, 2, 3])
    _csv(d, [(1, 1.0, 0.0, "abcdef012345"), (2, 0.5, 0.5, FP), (3, 0.1, 0.9, FP)])
    assert set(bar_scores(str(d))) == {2, 3}
    assert prune(str(d)) == []
    # an old quality.csv without the column: its rows are non-default (unevaluated under the current protocol)
    old = tmp_path / "old"
    old.mkdir()
    _ckpts(old, [1, 2, 3])
    (old / "quality.csv").write_text(f"iteration,train_wall_h,{SURVIVAL},{FALL_STUCK},passes_bar\n1,0.1,1.0,0.0,1\n")
    assert bar_scores(str(old)) == {} and prune(str(old)) == []


def test_write_result_names_a_non_default_json_by_its_fingerprint_and_upgrades_an_old_csv(tmp_path):
    from supermimic_mlx.gpc.evaluate_prior import DEFAULT_PROTOCOL_FP as FP
    from supermimic_mlx.gpc.evaluate_prior import write_result

    _ckpts(tmp_path, [7])
    ck = str(tmp_path / "ckpt_000007")
    bar = {"survival_rate": 0.8, "fall_stuck_rate": 0.2}
    res = lambda fp, **kw: {"iteration": 7, "wall_time": 3600.0, "passes_bar": False, "bar": bar,  # noqa: E731
                            "protocol_fp": fp, **kw}  # fmt: skip
    (tmp_path / "quality.csv").write_text(
        f"iteration,train_wall_h,{SURVIVAL},{FALL_STUCK},passes_bar\n1,0.1,1.0,0.0,1\n"
    )
    write_result(ck, res("abcdef012345", marker="other"))
    assert (tmp_path / "ckpt_000007_quality_abcdef012345.json").exists()
    assert (tmp_path / "ckpt_000007_quality.json").read_text() == "{}"  # the official file is untouched
    rows = list(csv.DictReader(open(tmp_path / "quality.csv")))
    assert [(r["iteration"], r["protocol"]) for r in rows] == [("1", ""), ("7", "abcdef012345")]
    write_result(ck, res(FP, marker="official"))
    assert json.loads((tmp_path / "ckpt_000007_quality.json").read_text())["marker"] == "official"
    assert list(csv.DictReader(open(tmp_path / "quality.csv")))[-1]["protocol"] == FP


def test_a_non_default_evaluation_never_becomes_the_official_result_or_prunes(run):
    from supermimic_mlx.gpc.evaluate_prior import bar_scores

    d, _ = run
    official = (d / "ckpt_000002_quality.json").read_bytes()
    weights = sorted(p.name for p in d.glob("ckpt_*.safetensors"))
    scores, n_rows = bar_scores(str(d)), len(_rows(d))
    other = [*PROTOCOL, "--steps", "50", "--seeds", "0"]
    fp = _fp(*other)
    assert fp != OFFICIAL_FP
    _evaluate("--ckpt", str(d / "ckpt_000002"), *other)
    assert (d / "ckpt_000002_quality.json").read_bytes() == official
    mine = json.loads((d / f"ckpt_000002_quality_{fp}.json").read_text())
    assert mine["protocol_fp"] == fp and mine["protocol"]["steps"] == 50 and mine["protocol"]["seeds"] == [0]
    assert bar_scores(str(d)) == scores
    rows = _rows(d)
    assert len(rows) == n_rows + 1 and rows[-1]["protocol"] == fp
    # --run_dir with the non-default protocol: evaluates what has no row of its own, never prunes
    _evaluate("--run_dir", str(d), "--watch", *other)
    assert sorted(p.name for p in d.glob("ckpt_*.safetensors")) == weights
    assert (d / "ckpt_000002_quality.json").read_bytes() == official
    assert bar_scores(str(d)) == scores
    assert {r["protocol"] for r in _rows(d) if r["protocol"] != OFFICIAL_FP} == {fp}


def test_the_prior_pins_its_teacher_for_the_evaluator_too(teacher, tmp_path):
    orig = tmp_path / "teacher"
    orig.mkdir()
    for ext in (".safetensors", ".json"):
        shutil.copy(teacher / f"{TEACHER_CKPT}{ext}", orig / f"{TEACHER_CKPT}{ext}")
    d = tmp_path / "prior"
    _run("supermimic_mlx.gpc.stage2", "--preset", "supergpc_prior", "--teacher", str(orig), *TINY, "--log_dir", str(d))
    shutil.rmtree(orig)  # the original is gone: the pinned copy in the run directory serves
    _evaluate("--ckpt", str(d / "ckpt_000002"), *PROTOCOL, "--seeds", "0")
    assert not (tmp_path / "teacher").exists()
    assert len(list(d.glob("ckpt_000002_quality_*.json"))) == 1  # (--seeds 0: not the default protocol)


def test_the_evaluator_refuses_another_corpus(run, tmp_path):
    d, _ = run
    for ext in (".safetensors", ".json"):
        shutil.copy(d / f"ckpt_000002{ext}", tmp_path / f"ckpt_000002{ext}")
    meta = json.loads((tmp_path / "ckpt_000002.json").read_text())
    fp = meta["corpus_fp"]
    meta["corpus_fp"] = "0" * 12
    (tmp_path / "ckpt_000002.json").write_text(json.dumps(meta))
    done = subprocess.run([sys.executable, "-c", RUNNER, OFFICIAL_FP, "--ckpt", str(tmp_path / "ckpt_000002"),
                           *PROTOCOL], cwd=ROOT, capture_output=True, text=True, timeout=600)  # fmt: skip
    assert done.returncode != 0 and "0" * 12 in done.stderr and fp in done.stderr, done.stderr[-2000:]
    assert not list(tmp_path.glob("*_quality*"))
