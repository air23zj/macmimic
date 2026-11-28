"""The GPC tracker presets (super-gpc's Stage 1 on MacMimic's trainer) and the new flags' defaults, from the parser
alone (supermimic_mlx.train trains at import; its command line lives in supermimic_mlx.train_args)."""

import pytest

from supermimic_mlx.train_args import PRESETS, parse_args

GPC_FLAGS = dict(pi_ref_skip=False, pi_fsq="16x7", pi_proprio_only=True, goal_robot_relative=True, self_collision=True,
                 goal_stride=5, precision="bf16")  # fmt: skip


def _diff(a, b) -> dict:
    return {k: v for k, v in vars(a).items() if v != vars(b)[k]}


def test_gpc_tracker_is_macmimic_plus_the_gpc_flags():
    a, m = parse_args(["--preset", "gpc_tracker"]), parse_args(["--preset", "macmimic"])
    assert _diff(a, m) == dict(GPC_FLAGS, preset="gpc_tracker")


def test_supergpc_tracker_is_blinkmimic_plus_super_gpc_settings():
    a, b = parse_args(["--preset", "supergpc_tracker"]), parse_args(["--preset", "blinkmimic"])
    own = dict(GPC_FLAGS, pi_batch=4096, wm_batches=10, wm_hidden="2048,2048,2048", eprobe_tile=300,
               eprobe_lead_min=200, eprobe_lead_max=450, wm_mirror=0.0, iterations=6000)  # fmt: skip
    for k, v in own.items():
        assert getattr(a, k) == v, k
    # the probe tiles and lead-ins are stated explicitly but equal the parser's defaults, which blinkmimic keeps
    assert set(_diff(a, b)) == set(own) - {"eprobe_tile", "eprobe_lead_min", "eprobe_lead_max"} | {"preset"}


def test_new_flags_are_off_by_default():
    for name in sorted(set(PRESETS) - {"gpc_tracker", "supergpc_tracker"}):
        a = parse_args(["--preset", name])
        assert a.pi_fsq == "", name
        assert (a.pi_proprio_only, a.goal_robot_relative, a.self_collision) == (False, False, False), name


def test_ref_skip_with_a_robot_relative_goal_is_an_error(capsys):
    # the skip adds q_ref(f+1) read from the reference-frame goal; the robot-relative window does not carry it there
    with pytest.raises(SystemExit):
        parse_args(["--preset", "macmimic", "--goal_robot_relative"])
    err = capsys.readouterr().err
    assert "--pi_ref_skip" in err and "--goal_robot_relative" in err
    parse_args(["--preset", "macmimic", "--goal_robot_relative", "--no-pi_ref_skip"])  # without the skip: fine
