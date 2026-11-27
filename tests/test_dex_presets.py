"""A preset fills in only the flags the command line left out: a flag set explicitly wins, even when it is set to the
parser's default (e.g. `--preset macmimic --pi_batch 1024` reproduces MacMimic at the faithful policy batch)."""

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
