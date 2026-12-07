"""A preset fills in only the flags the command line left out: a flag set explicitly wins, even when it is set to the
parser's default (e.g. `--preset macmimic --pi_batch 1024` reproduces MacMimic at the faithful policy batch)."""

import json

import pytest

from supermimic_mlx.dex.train import PRESETS, parse


def test_preset_fills_unset_flags():
    for name in PRESETS:
        a = parse(["--preset", name])
        for k, v in PRESETS[name].items():
            assert getattr(a, k) == v, (name, k)


def test_the_30_minute_preset_is_macmimic_plus_its_recipe():
    """macmimic30 (2026-11-25): MacMimic with 2,048 starts x 6 world-model updates, collection noise 0.5, the cube
    symmetry, the hand's points + signed distances in the cube frame, a 768-wide world model, and the faster actor."""
    a, m = parse(["--preset", "macmimic30"]), parse(["--preset", "macmimic"])
    want = dict(wm_hidden="768,768,768", pi_batch=2048, wm_batches=6, action_noise=0.5, wm_cube_sym=True,
                wm_hand_geom=True, wm_hand_sdf=True, pi_lr_mult=4.0, overlap=True, critic_rows=8192, pi_ema=0.99,
                precision="bf16")
    for k, v in want.items():
        assert getattr(a, k) == v, k
    for k in ("wm_lr_mult", "wm_opt", "wm_only_iters", "ln_bf16", "head_true_memory", "horizon"):
        assert getattr(a, k) == getattr(m, k), k


def test_the_25_minute_preset_is_macmimic30_plus_stagger_and_the_kinematics_kernel():
    a, b = parse(["--preset", "macmimic25"]), parse(["--preset", "macmimic30", "--stagger_starts", "--fk_grad", "analytic"])
    assert vars(a) | {"preset": None} == vars(b) | {"preset": None}
    assert a.stagger_starts and a.fk_grad == "analytic"


def test_explicit_flag_beats_preset_even_at_the_default():
    a = parse(["--preset", "macmimic", "--pi_batch", "1024", "--wm_batches", "10", "--wm_lr_mult", "1.0"])
    assert (a.pi_batch, a.wm_batches, a.wm_lr_mult) == (1024, 10, 1.0)
    assert a.wm_hidden == "1024,1024,1024"  # the rest of the preset still applies


def test_faithful_preset_is_the_parser_defaults():
    assert parse([]) == parse(["--preset", "dexsupermimic"])
    assert parse([]).pi_batch == 1024


def test_the_faithful_pen_preset_has_upstreams_precision_layout_and_imagination_starts():
    """--precision mixed (world model + critic bf16, actor + termination head fp32) and imagination starts from the
    held-out worlds too: upstream's behaviours, in the faithful pen recipe only."""
    a = parse(["--preset", "pen_dexsupermimic"])
    assert a.precision == "mixed" and a.imag_starts_holdout is True
    for name, prec in (("pen_macmimic", "bf16"), ("macmimic30", "bf16"), ("macmimic25", "bf16"), ("macmimic", "auto"),
                       ("dexsupermimic", "auto")):
        b = parse(["--preset", name])
        assert (b.precision, b.imag_starts_holdout) == (prec, False), name


def test_pen_task_alone_resolves_to_the_faithful_pen_preset():
    a = parse(["--task", "hand2-pen-spin"])
    assert a.preset == "pen_dexsupermimic"
    for k, v in PRESETS["pen_dexsupermimic"].items():
        assert getattr(a, k) == v, k
    assert a.precision == "mixed" and a.imag_starts_holdout is True


def test_pen_task_with_a_reorient_preset_is_an_error():
    with pytest.raises(SystemExit):
        parse(["--task", "hand2-pen-spin", "--preset", "macmimic"])


def test_defaults_without_task_or_preset_stay_the_reorient_recipe():
    a = parse([])
    assert (a.preset, a.task) == ("dexsupermimic", "hand2-reorient")


def test_a_pen_preset_alone_still_works():
    a = parse(["--preset", "pen_macmimic"])
    assert a.task == "hand2-pen-spin" and a.preset == "pen_macmimic"


def test_pen_presets():
    """pen_dexsupermimic: Dex-Supermimic's pen recipe (its reorient hyperparameters on 2,048 worlds, Adam everywhere,
    the 4x imagined velocity noise). pen_macmimic: macmimic30's levers that carry over (no cube symmetry, no hand-in-cube
    world-model inputs, no staggered starts) on 1,024 worlds, the simulator's velocity noise. Both: recipe 03, the
    termination head from iteration 800, the upstream evaluation's 2,000 steps."""
    a = parse(["--preset", "pen_dexsupermimic"])
    want = dict(task="hand2-pen-spin", num_envs=2048, wm_hidden="2048,2048,2048", wm_batches=10, wm_opt="adam",
                wm_lr_mult=1.0, utd=0.4, horizon=32, pi_batch=1024, pi_opt="adam", pi_lr_mult=1.0, pi_ema=0.0,
                action_noise=0.1, imag_vel_noise_4x=True, iterations=8000, overlap=False, head_true_memory="recorded")  # fmt: skip
    for k, v in want.items():
        assert getattr(a, k) == v, k
    b = parse(["--preset", "pen_macmimic"])
    want = dict(task="hand2-pen-spin", num_envs=1024, wm_hidden="768,768,768", wm_batches=6, wm_opt="muon",
                wm_lr_mult=8.0, wm_only_iters=0, pi_batch=2048, action_noise=0.5, pi_lr_mult=4.0, pi_ema=0.99,
                overlap=True, critic_rows=8192, precision="bf16", ln_bf16=True, fk_grad="analytic",
                head_true_memory="next", imag_vel_noise_4x=False, wm_cube_sym=False, wm_hand_geom=False,
                wm_hand_sdf=False, stagger_starts=False)  # fmt: skip
    for k, v in want.items():
        assert getattr(b, k) == v, k
    for p in (a, b):
        assert p.recipe == "03" and p.eval_steps == 2000
        assert p.wm_only_iters + p.failure_warmup_iters == 800  # the trainer's switch iteration


REORIENT_ONLY = [["--wm_cube_sym"], ["--imag_goal_frac", "0.25"], ["--wm_gravity"], ["--wm_hand_geom"], ["--wm_hand_sdf"],
                 ["--wm_hand_vel"], ["--wm_geom_reuse_fk"], ["--wm_geom_sg"], ["--wm_kin_prior"], ["--stagger_starts"],
                 ["--imag_obs_noise", "no_outliers"], ["--exact_com"], ["--release_layout"], ["--hard_task"]]  # fmt: skip


def _error(capsys) -> str:
    """argparse's error line (the usage line before it names every flag)."""
    line = capsys.readouterr().err.strip().splitlines()[-1]
    assert " error: " in line, line
    return line


@pytest.mark.parametrize("flag", REORIENT_ONLY, ids=lambda f: f[0])
def test_reorient_options_rejected_for_the_pen(flag, capsys):
    with pytest.raises(SystemExit):
        parse(["--preset", "pen_macmimic", *flag])
    assert " ".join(flag if flag[0] == "--imag_obs_noise" else flag[:1]) in _error(capsys)


def test_task_presets_and_options_are_checked(capsys):
    """A reorient preset's cube options on the pen, a pen preset or a pen option on a reorient task: errors."""
    for argv, name in ((["--task", "hand2-pen-spin", "--preset", "macmimic25"], "pen presets"),
                       (["--preset", "pen_macmimic", "--task", "hand2-reorient"], "--preset pen_macmimic"),
                       (["--imag_vel_noise_4x"], "--imag_vel_noise_4x"), (["--task", "hand1-reorient", "--recipe", "03"], "--recipe")):  # fmt: skip
        with pytest.raises(SystemExit):
            parse(argv)
        assert name in _error(capsys), argv
    parse(["--task", "hand2-pen-spin", "--preset", "pen_macmimic", "--imag_obs_noise", "off"])  # nothing cube-specific


# parse(["--preset", "macmimic25"]) before the pen task (81686f2), plus the options added since (the pen's and the general ones) at their defaults
DEFAULTS_81686F2 = {
    "preset": "dexsupermimic", "task": "hand2-reorient", "log_dir": "logs/dex/run", "seed": 0, "num_envs": 1024,
    "iterations": 8000, "max_hours": None, "init_from": None, "init_parts": "wm,fail", "stop_after": None,
    "buffer_steps": 1000, "warmup_steps": 64, "utd": 0.4, "wm_hidden": "2048,2048,2048", "wm_batches": 10,
    "wm_batch": 2048, "wm_window": 8, "wm_failure_frac": 0.25, "wm_failure_horizon": 16, "wm_only_iters": 500,
    "failure_warmup_iters": 300, "wm_lr_mult": 1.0, "pi_lr_mult": 1.0, "critic_lr_mult": 1.0, "pi_lr_end_mult": None,
    "pi_lr_decay_from": 0, "pi_lr_decay_to": 1, "imag_obs_noise": "full", "pi_batch": 1024, "fk_grad": "autodiff",
    "imag_goal_frac": 0.0, "imag_goal_max": 1.0, "pi_steps": 1, "failure_clip": 0.1, "act_grad_clip": 0.0,
    "horizon": 32, "pi_lam": 1.0, "critic_epochs": 5, "critic_minibatches": 4, "critic_rows": 0, "lr": 0.0002,
    "lr_decay_iters": 250000, "lr_final_ratio": 0.03, "action_noise": 0.1, "action_noise_spread": 0.0,
    "action_noise_rho": 0.0, "action_noise_end": None, "action_noise_decay_to": 1, "late_from": 0,
    "late_pi_batch": None, "late_wm_batches": None, "late_critic_epochs": None, "late_head_every": None, "pi_ema": 0.0,
    "pi_opt": "adam", "pi_muon_scale": 0.2, "pi_beta1": 0.9, "pi_beta2": 0.95, "wm_opt": "adam", "start_recent": 0,
    "wm_hand_geom": False, "wm_geom_reuse_fk": False, "wm_hand_sdf": False, "wm_hand_vel": False,
    "wm_kin_prior": False, "wm_geom_sg": False, "head_every": 1, "stagger_starts": False, "wm_gravity": False,
    "wm_cube_sym": False, "wm_wd": 0.0, "precision": "auto", "ln_bf16": False, "hard_task": False, "exact_com": False,
    "release_layout": False, "head_true_memory": "recorded", "holdout_every": 50, "log_every": 50, "ckpt_every": 500,
    "eval_envs": 64, "eval_steps": 1500, "keep_all_ckpts": False, "profile": False, "overlap": False,
    "sim_threads": None,
}  # fmt: skip
MACMIMIC25_81686F2 = {
    "preset": "macmimic25", "wm_hidden": "768,768,768", "wm_batches": 6, "wm_only_iters": 0, "wm_lr_mult": 8.0,
    "pi_lr_mult": 4.0, "pi_batch": 2048, "fk_grad": "analytic", "critic_rows": 8192, "action_noise": 0.5,
    "pi_ema": 0.99, "wm_opt": "muon", "wm_hand_geom": True, "wm_hand_sdf": True, "stagger_starts": True,
    "wm_cube_sym": True, "precision": "bf16", "ln_bf16": True, "head_true_memory": "next", "overlap": True,
}  # fmt: skip
ADDED_SINCE_81686F2 = {"recipe": "03", "imag_vel_noise_4x": False, "imag_starts_holdout": False, "freeze_head": False,
            "action_noise_decay_from": 0, "grasp_library": "data/dexgo/grasps", "num_objects": 0,
            "wrist_noise_mult": 1.0, "goal_kernel_wide": 0.0, "keep_full_states": False,
            "wrist_track": "snap", "wrist_pos_step": 0.03, "torque_weight": 0.01, "drop_penalty": -30.0}  # fmt: skip


def test_reorient_presets_unchanged():
    assert vars(parse(["--preset", "macmimic25"])) == DEFAULTS_81686F2 | MACMIMIC25_81686F2 | ADDED_SINCE_81686F2
    assert vars(parse([])) == DEFAULTS_81686F2 | ADDED_SINCE_81686F2


# ------------------------------------------------------------------ DexGO (--task dexgo)
DEXGO_WRIST_TRACK = "ramp2"  # dexgo_macmimic's (ruling P3-n's decision rule, docs/dexgo_hillclimb.md "Wrist tracking")


def test_dexgo_preset_is_pen_macmimic_for_dexgo():
    """dexgo_macmimic starts as pen_macmimic's recipe on DexGO's task (Phase 3 tunes it), with collection noise 0.1
    (ruling C1-a), the per-start action-gradient clip 3 (ruling P3-k) and its wrist tracking (rulings P3-m, P3-n)."""
    own = {"task": "dexgo", "action_noise": 0.1, "act_grad_clip": 3.0, "wrist_track": DEXGO_WRIST_TRACK,
           "wrist_pos_step": 0.015}
    assert PRESETS["dexgo_macmimic"] == PRESETS["pen_macmimic"] | own
    a, b = parse(["--preset", "dexgo_macmimic"]), parse(["--preset", "pen_macmimic"])
    for k, v in PRESETS["pen_macmimic"].items():
        if k not in ("task", "action_noise", "act_grad_clip"):
            assert getattr(a, k) == v, k
    same = {"preset": None, "task": None, "action_noise": None, "act_grad_clip": None, "wrist_track": None,
            "wrist_pos_step": None}
    assert vars(a) | same == vars(b) | same
    assert a.task == "dexgo" and a.head_true_memory == "next"
    assert a.act_grad_clip == 3.0 and b.act_grad_clip == 0.0
    assert (a.wrist_track, b.wrist_track) == (DEXGO_WRIST_TRACK, "snap")


def test_dexgo_task_alone_resolves_to_its_preset():
    a = parse(["--task", "dexgo"])
    assert a.preset == "dexgo_macmimic"
    assert vars(a) == vars(parse(["--preset", "dexgo_macmimic"]))
    assert (a.grasp_library, a.num_objects) == ("data/dexgo/grasps", 0)


def test_a_dexgo_preset_alone_sets_its_task():
    a = parse(["--preset", "dexgo_macmimic", "--num_objects", "3", "--grasp_library", "elsewhere"])
    assert (a.task, a.preset, a.num_objects, a.grasp_library) == ("dexgo", "dexgo_macmimic", 3, "elsewhere")


@pytest.mark.parametrize("flag", [*REORIENT_ONLY, ["--recipe", "03"], ["--imag_vel_noise_4x"]], ids=lambda f: f[0])
def test_dexgo_options_checked(flag, capsys):
    """The reorient-only options (REORIENT_ONLY at a non-neutral value, the cube's outliers) and the pen's options are
    errors with --task dexgo."""
    with pytest.raises(SystemExit):
        parse(["--task", "dexgo", *flag])
    assert " ".join(flag if flag[0] == "--imag_obs_noise" else flag[:1]) in _error(capsys)


def test_dexgo_presets_and_options_on_other_tasks(capsys):
    """DexGO's preset and options on the reorient and pen tasks (--goal_kernel_wide even at 0, --keep_full_states,
    --wrist_track even at snap), another task's preset on DexGO, a negative or non-finite --goal_kernel_wide, an unknown
    --wrist_track: errors."""
    for argv, name in ((["--task", "hand2-reorient", "--grasp_library", "data/dexgo/grasps"], "--grasp_library"),
                       (["--task", "hand1-reorient", "--num_objects", "2"], "--num_objects"),
                       (["--preset", "pen_macmimic", "--grasp_library", "x"], "--grasp_library"),
                       (["--preset", "dexgo_macmimic", "--task", "hand2-reorient"], "--preset dexgo_macmimic"),
                       (["--preset", "dexgo_macmimic", "--task", "hand2-pen-spin"], "pen presets"),
                       (["--task", "dexgo", "--preset", "pen_macmimic"], "dexgo presets"),
                       (["--task", "dexgo", "--preset", "macmimic25"], "dexgo presets"),
                       (["--task", "dexgo", "--num_objects", "-1"], "--num_objects"),
                       (["--task", "hand2-reorient", "--goal_kernel_wide", "4"], "--goal_kernel_wide"),
                       (["--preset", "macmimic25", "--goal_kernel_wide", "0"], "--goal_kernel_wide"),
                       (["--preset", "pen_macmimic", "--goal_kernel_wide", "4"], "--goal_kernel_wide"),
                       (["--task", "dexgo", "--goal_kernel_wide", "-1"], "--goal_kernel_wide"),
                       (["--task", "dexgo", "--goal_kernel_wide", "nan"], "--goal_kernel_wide"),
                       (["--task", "dexgo", "--goal_kernel_wide", "inf"], "--goal_kernel_wide"),
                       (["--preset", "macmimic25", "--keep_full_states"], "--keep_full_states"),
                       (["--preset", "pen_macmimic", "--keep_full_states"], "--keep_full_states"),
                       (["--task", "hand2-reorient", "--wrist_track", "ramp"], "--wrist_track"),
                       (["--preset", "macmimic25", "--wrist_track", "snap"], "--wrist_track"),
                       (["--preset", "pen_macmimic", "--wrist_track", "soft"], "--wrist_track"),
                       (["--task", "hand2-reorient", "--wrist_pos_step", "0.015"], "--wrist_pos_step"),
                       (["--preset", "pen_macmimic", "--wrist_pos_step", "0.03"], "--wrist_pos_step"),
                       (["--task", "hand2-reorient", "--torque_weight", "0.0025"], "--torque_weight"),
                       (["--preset", "pen_macmimic", "--torque_weight", "0.01"], "--torque_weight"),
                       (["--task", "dexgo", "--torque_weight", "-0.01"], "--torque_weight"),
                       (["--task", "dexgo", "--torque_weight", "nan"], "--torque_weight"),
                       (["--task", "dexgo", "--torque_weight", "inf"], "--torque_weight"),
                       (["--task", "hand2-reorient", "--drop_penalty", "-90"], "--drop_penalty"),
                       (["--preset", "pen_macmimic", "--drop_penalty", "-30"], "--drop_penalty"),
                       (["--task", "dexgo", "--drop_penalty", "1"], "--drop_penalty"),
                       (["--task", "dexgo", "--drop_penalty", "nan"], "--drop_penalty"),
                       (["--task", "dexgo", "--drop_penalty", "-inf"], "--drop_penalty"),
                       (["--task", "dexgo", "--wrist_pos_step", "0"], "--wrist_pos_step"),
                       (["--task", "dexgo", "--wrist_pos_step", "0.06"], "--wrist_pos_step"),
                       (["--task", "dexgo", "--wrist_track", "pd"], "--wrist_track")):  # fmt: skip
        with pytest.raises(SystemExit):
            parse(argv)
        assert name in _error(capsys), argv
    parse(["--task", "dexgo", "--imag_obs_noise", "off"])  # nothing cube-specific
    assert not parse(["--task", "dexgo"]).keep_full_states  # --keep_full_states: DexGO's, off by default
    assert parse(["--task", "dexgo", "--keep_full_states"]).keep_full_states


def test_dexgo_wide_goal_kernel_option():
    """Ruling P3-h: --goal_kernel_wide W is DexGO's (an error on the other tasks, above), off (0) by default, the
    paper's reward; the dexgo preset does not set it."""
    assert "goal_kernel_wide" not in PRESETS["dexgo_macmimic"]
    assert parse(["--task", "dexgo"]).goal_kernel_wide == 0.0
    assert parse(["--task", "dexgo", "--goal_kernel_wide", "4"]).goal_kernel_wide == 4.0
    assert parse(["--preset", "dexgo_macmimic", "--goal_kernel_wide", "2.5"]).goal_kernel_wide == 2.5


def test_dexgo_wrist_track_option(tmp_path):
    """Ruling P3-m: --wrist_track is DexGO's (an error on the other tasks, above, which record snap, the parser's
    default); the dexgo preset sets its own default and the flag overrides it. A resumed run (--init_parts all) keeps
    its checkpoint's tracking unless the flag is given: a checkpoint from before the option resumes with snap, one
    that recorded ramp3 with ramp3; a partial init (--init_parts wm) takes the preset's."""
    preset = PRESETS["dexgo_macmimic"]["wrist_track"]
    assert parse(["--task", "dexgo"]).wrist_track == preset
    for t in ("snap", "ramp", "ramp2", "ramp3", "ramp4", "ramp5", "soft"):
        assert parse(["--task", "dexgo", "--wrist_track", t]).wrist_track == t
    assert parse(["--preset", "pen_macmimic"]).wrist_track == "snap"
    old, new = tmp_path / "old", tmp_path / "new"
    for d, args in ((old, {"task": "dexgo"}), (new, {"task": "dexgo", "wrist_track": "ramp3"})):
        d.mkdir()
        (d / "last.json").write_text(json.dumps({"iteration": 3, "args": args}))
    resume = ["--task", "dexgo", "--init_parts", "all", "--init_from"]
    assert parse([*resume, str(old)]).wrist_track == "snap"
    assert parse([*resume, str(old / "last")]).wrist_track == "snap"
    assert parse([*resume, str(new)]).wrist_track == "ramp3"
    assert parse([*resume, str(old), "--wrist_track", "soft"]).wrist_track == "soft"
    assert parse([*resume, str(tmp_path / "missing")]).wrist_track == preset  # the resume itself fails on it
    assert parse(["--task", "dexgo", "--init_from", str(old), "--init_parts", "wm"]).wrist_track == preset


def test_dexgo_wrist_pos_step_option(tmp_path):
    """Ruling P3-p: --wrist_pos_step is DexGO's (an error on the other tasks, above, which record 0.03, the parser's
    default); the dexgo preset halves it to 0.015 and the flag overrides it. A resumed run (--init_parts all) keeps its
    checkpoint's step unless the flag is given: a meta without the key resumes 0.03, one with 0.015 resumes 0.015; a
    partial init takes the preset's."""
    assert PRESETS["dexgo_macmimic"]["wrist_pos_step"] == 0.015
    assert parse(["--task", "dexgo"]).wrist_pos_step == 0.015
    assert parse(["--task", "dexgo", "--wrist_pos_step", "0.03"]).wrist_pos_step == 0.03
    assert parse(["--preset", "pen_macmimic"]).wrist_pos_step == 0.03
    assert parse([]).wrist_pos_step == 0.03
    old, new = tmp_path / "old", tmp_path / "new"
    for d, args in ((old, {"task": "dexgo"}), (new, {"task": "dexgo", "wrist_pos_step": 0.015})):
        d.mkdir()
        (d / "last.json").write_text(json.dumps({"iteration": 3, "args": args}))
    resume = ["--task", "dexgo", "--init_parts", "all", "--init_from"]
    assert parse([*resume, str(old)]).wrist_pos_step == 0.03
    assert parse([*resume, str(old / "last")]).wrist_pos_step == 0.03
    assert parse([*resume, str(new)]).wrist_pos_step == 0.015
    assert parse([*resume, str(old), "--wrist_pos_step", "0.02"]).wrist_pos_step == 0.02
    assert parse([*resume, str(tmp_path / "missing")]).wrist_pos_step == 0.015  # the resume itself fails on it
    assert parse(["--task", "dexgo", "--init_from", str(old), "--init_parts", "wm"]).wrist_pos_step == 0.015


def test_dexgo_torque_weight_option(tmp_path):
    """Ruling P3-t: --torque_weight is DexGO's (an error on the other tasks, above, which record 0.01, the parser's
    default and the paper's); the preset leaves it at 0.01 and the flag overrides it. A resumed run (--init_parts all)
    keeps its checkpoint's weight unless the flag is given: a meta without the key resumes 0.01, one with 0.0025
    resumes 0.0025; a partial init takes the default."""
    assert "torque_weight" not in PRESETS["dexgo_macmimic"]
    assert parse(["--task", "dexgo"]).torque_weight == 0.01
    assert parse(["--task", "dexgo", "--torque_weight", "0.0025"]).torque_weight == 0.0025
    assert parse(["--task", "dexgo", "--torque_weight", "0"]).torque_weight == 0.0
    assert parse(["--preset", "pen_macmimic"]).torque_weight == 0.01
    assert parse([]).torque_weight == 0.01
    old, new = tmp_path / "old", tmp_path / "new"
    for d, args in ((old, {"task": "dexgo"}), (new, {"task": "dexgo", "torque_weight": 0.0025})):
        d.mkdir()
        (d / "last.json").write_text(json.dumps({"iteration": 3, "args": args}))
    resume = ["--task", "dexgo", "--init_parts", "all", "--init_from"]
    assert parse([*resume, str(old)]).torque_weight == 0.01
    assert parse([*resume, str(new)]).torque_weight == 0.0025
    assert parse([*resume, str(new / "last")]).torque_weight == 0.0025
    assert parse([*resume, str(new), "--torque_weight", "0.005"]).torque_weight == 0.005
    assert parse([*resume, str(new), "--torque_weight", "0.01"]).torque_weight == 0.01
    assert parse([*resume, str(tmp_path / "missing")]).torque_weight == 0.01  # the resume itself fails on it
    assert parse(["--task", "dexgo", "--init_from", str(new), "--init_parts", "wm"]).torque_weight == 0.01


def test_dexgo_drop_penalty_option(tmp_path):
    """Ruling P3-u: --drop_penalty is DexGO's (an error on the other tasks, above, which record -30, the parser's
    default and the paper's); the preset leaves it at -30 and the flag overrides it. A resumed run (--init_parts all)
    keeps its checkpoint's penalty unless the flag is given: a meta without the key resumes -30, one with -90 resumes
    -90 (from the run directory, its last.* or a state_* file, which carry the same meta); a partial init takes the
    default; a resumed value that is not a finite reward <= 0 is an error too."""
    assert "drop_penalty" not in PRESETS["dexgo_macmimic"]
    assert parse(["--task", "dexgo"]).drop_penalty == -30.0
    assert parse(["--task", "dexgo", "--drop_penalty", "-90"]).drop_penalty == -90.0
    assert parse(["--task", "dexgo", "--drop_penalty", "0"]).drop_penalty == 0.0
    assert parse(["--preset", "pen_macmimic"]).drop_penalty == -30.0
    assert parse([]).drop_penalty == -30.0
    old, new = tmp_path / "old", tmp_path / "new"
    for d, args in ((old, {"task": "dexgo"}), (new, {"task": "dexgo", "drop_penalty": -90.0})):
        d.mkdir()
        for stem in ("last", "state_000003"):
            (d / f"{stem}.json").write_text(json.dumps({"iteration": 3, "args": args}))
    resume = ["--task", "dexgo", "--init_parts", "all", "--init_from"]
    assert parse([*resume, str(old)]).drop_penalty == -30.0
    assert parse([*resume, str(new)]).drop_penalty == -90.0
    assert parse([*resume, str(new / "last")]).drop_penalty == -90.0
    assert parse([*resume, str(new / "state_000003")]).drop_penalty == -90.0
    assert parse([*resume, str(old / "state_000003")]).drop_penalty == -30.0
    assert parse([*resume, str(new), "--drop_penalty", "-60"]).drop_penalty == -60.0
    assert parse([*resume, str(new), "--drop_penalty", "-30"]).drop_penalty == -30.0
    assert parse([*resume, str(tmp_path / "missing")]).drop_penalty == -30.0  # the resume itself fails on it
    assert parse(["--task", "dexgo", "--init_from", str(new), "--init_parts", "wm"]).drop_penalty == -30.0
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "last.json").write_text(json.dumps({"iteration": 3, "args": {"task": "dexgo", "drop_penalty": 5.0}}))
    with pytest.raises(SystemExit):
        parse([*resume, str(bad)])
    assert parse([*resume, str(bad), "--drop_penalty", "-90"]).drop_penalty == -90.0


def test_dexgo_records_the_head_memory_it_uses():
    """Ruling T7-c: --head_true_memory recorded is not an error for DexGO, but DexGoLearner always uses the next
    memory, so the parsed args (args.json, the checkpoints' meta) say "next"; the other tasks keep the flag's value."""
    assert parse(["--task", "dexgo", "--head_true_memory", "recorded"]).head_true_memory == "next"
    assert parse(["--preset", "dexgo_macmimic", "--head_true_memory", "recorded"]).head_true_memory == "next"
    assert parse(["--preset", "pen_macmimic", "--head_true_memory", "recorded"]).head_true_memory == "recorded"
    assert parse(["--preset", "macmimic25", "--head_true_memory", "recorded"]).head_true_memory == "recorded"


def test_dexgo_collection_noise_and_the_pens():
    """Ruling C1-a: DexGO's incremental actions turn collection noise into a random walk, so its preset collects at
    0.1, one level for the wrist and the fingers (--wrist_noise_mult 1, no schedule); the pen's presets keep theirs
    (0.5; pen_macmimic12k's 0.5 -> 0.1 over its last 4,000 iterations), the reorient presets theirs."""
    a = parse(["--task", "dexgo"])
    assert (a.action_noise, a.wrist_noise_mult, a.action_noise_end) == (0.1, 1.0, None)
    assert parse(["--task", "dexgo", "--wrist_noise_mult", "0.5"]).wrist_noise_mult == 0.5
    for name, noise in (("pen_macmimic", 0.5), ("pen_dexsupermimic", 0.1), ("macmimic25", 0.5), ("dexsupermimic", 0.1)):
        assert parse(["--preset", name]).action_noise == noise, name
    p12 = parse(["--preset", "pen_macmimic12k"])
    assert (p12.action_noise, p12.action_noise_end, p12.action_noise_decay_from, p12.action_noise_decay_to) == (
        0.5, 0.1, 8000, 12000)  # fmt: skip


def test_init_parts_checked(capsys):
    """--init_parts without --init_from is an error on every task (it was ignored); unknown parts are errors; all
    (DexGO's resume) stands alone and is DexGO's, like curriculum; --wrist_noise_mult is DexGO's. Without these flags
    every preset parses as before (test_reorient_presets_unchanged, the pen presets above)."""
    for argv, name in ((["--init_parts", "wm"], "--init_parts needs --init_from"),
                       (["--preset", "pen_macmimic", "--init_parts", "fail"], "--init_parts needs --init_from"),
                       (["--task", "dexgo", "--init_parts", "all"], "--init_parts needs --init_from"),
                       (["--init_from", "x", "--init_parts", "wm,head"], "unknown part(s) head"),
                       (["--task", "dexgo", "--init_from", "x", "--init_parts", "all,wm"], "all stands alone"),
                       (["--init_from", "x", "--init_parts", "all"], "--init_parts all"),
                       (["--preset", "pen_macmimic", "--init_from", "x", "--init_parts", "all"], "--init_parts all"),
                       (["--preset", "macmimic25", "--wrist_noise_mult", "0.5"], "--wrist_noise_mult"),
                       (["--task", "dexgo", "--wrist_noise_mult", "-1"], "--wrist_noise_mult")):  # fmt: skip
        with pytest.raises(SystemExit):
            parse(argv)
        assert name in _error(capsys), argv
    assert parse(["--init_from", "x"]).init_parts == "wm,fail"  # the default parts with --init_from, as before
    assert parse(["--task", "dexgo", "--init_from", "x", "--init_parts", "all"]).init_parts == "all"
    assert parse(["--task", "dexgo", "--init_from", "x", "--init_parts", "wm,curriculum"]).init_parts == "wm,curriculum"
