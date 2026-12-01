import json

import numpy as np
import pytest

from supermimic_mlx.dex.dexgo.curriculum import ETA, WIDTHS, WINDOW, Curriculum
from supermimic_mlx.dex.dexgo.goals import TASKS


def feed(c, task, k, frac=1.0, tol=False):
    """k reports at the task's current level; the first round(frac*k) succeed."""
    lvl = int(c.level[task])
    ok = round(frac * k)
    for j in range(k):
        c.report(task, lvl, j < ok, tol)


def step(c, task):
    feed(c, task, WINDOW)


def test_initial_state():
    c = Curriculum()
    assert [t for t, u in zip(TASKS, c.unlocked) if u] == ["R", "T", "G", "L"]
    assert all(c.width(i) == 10.0 for i in range(15))
    w = c.weights()
    assert (w[:4] == 1).all() and (w[4:] == 0).all()


def test_steps_after_400_goals_above_eta():
    c = Curriculum()
    feed(c, 0, 399)
    assert c.width(0) == 10.0
    c.report(0, 0, True, False)
    assert c.width(0) == 8.0
    feed(c, 1, 400, 0.4)
    assert c.width(1) == 10.0
    feed(c, 2, 400, 161 / 400)
    assert c.width(2) == 8.0
    assert ETA == 0.4


def test_window_restarts_at_the_new_width():
    c = Curriculum()
    step(c, 0)
    for _ in range(WINDOW):
        c.report(0, 0, True, False)  # stale level
    assert c.level[0] == 1
    feed(c, 0, 399)
    assert c.level[0] == 1
    c.report(0, 1, True, False)
    assert c.level[0] == 2


def test_last_width_holds():
    c = Curriculum()
    for _ in range(len(WIDTHS) + 3):
        step(c, 0)
    assert c.width(0) == 0.5


def test_unlocking_graph():
    c = Curriculum()
    R, T, G, L = (TASKS.index(t) for t in "RTGL")
    RT, RG, RL, TL, TG, GL = (TASKS.index(t) for t in ("RT", "RG", "RL", "TL", "TG", "GL"))
    for _ in range(8):
        step(c, R)
    for k in range(7):
        step(c, T)
        assert not c.unlocked[RT]
    step(c, T)  # T's 8th step: 1.4
    assert c.width(T) == 1.4 and c.unlocked[RT]
    assert not c.unlocked[RG]
    RTL = TASKS.index("RTL")
    for _ in range(8):
        step(c, L)
    assert c.unlocked[RL] and c.unlocked[TL] and not c.unlocked[RTL]
    for t in (RT, RL, TL):
        for _ in range(8):
            step(c, t)
    assert c.unlocked[RTL]
    assert not c.unlocked[TASKS.index("RTGL")]
    for _ in range(8):
        step(c, G)
    for t in ("RG", "TG", "GL"):
        for _ in range(8):
            step(c, TASKS.index(t))
    for t in ("RTG", "RGL", "TGL", "RTL"):
        assert not c.unlocked[TASKS.index("RTGL")]
        for _ in range(8):
            step(c, TASKS.index(t))
    assert c.unlocked[TASKS.index("RTGL")]


def test_weights_and_sampling():
    c = Curriculum()
    for _ in range(100):
        c.report(0, 5, False, True)  # p from success_tol at any width
    for _ in range(100):
        c.report(1, 0, False, False)
    for _ in range(300):
        c.report(1, 0, False, True)
    assert c.p()[0] == 1.0 and c.p()[1] == 0.75 and c.p()[4] == 0.0
    w = c.weights()
    rng = np.random.default_rng(0)
    s = c.sample(40000, rng)
    freq = np.bincount(s, minlength=15) / len(s)
    assert np.abs(freq - w / w.sum()).max() < 0.02
    assert (freq[4:] == 0).all()
    for i in range(4):
        for _ in range(WINDOW):
            c.report(i, 0, False, True)
    assert c.weights().sum() == 0
    freq = np.bincount(c.sample(40000, rng), minlength=15) / 40000
    assert np.abs(freq[:4] - 0.25).max() < 0.02 and (freq[4:] == 0).all()


def test_state_roundtrip():
    c = Curriculum()
    rng = np.random.default_rng(1)
    for _ in range(3000):
        t = int(c.sample(1, rng)[0])
        c.report(t, int(c.level[t]), rng.random() < 0.7, rng.random() < 0.5)
    d = json.loads(json.dumps(c.state_dict()))
    c2 = Curriculum()
    c2.load_state_dict(d)
    assert np.array_equal(c.level, c2.level) and np.array_equal(c.unlocked, c2.unlocked)
    assert np.array_equal(c.p(), c2.p()) and np.array_equal(c.weights(), c2.weights())
    assert c.summary() == c2.summary()
    feed(c, 0, 400)
    feed(c2, 0, 400)
    assert c.summary() == c2.summary()


def test_widths_follow_the_levels():
    """widths(): every task's current width, imagination's kernel widths (DexGoLearner.widths, ruling I2)."""
    c = Curriculum()
    np.testing.assert_array_equal(c.widths(), np.full(15, WIDTHS[0], np.float32))
    step(c, 1)
    step(c, 1)
    w = c.widths()
    assert w.dtype == np.float32 and w[1] == np.float32(WIDTHS[2]) and (np.delete(w, 1) == WIDTHS[0]).all()
    np.testing.assert_array_equal(w, np.float32([c.width(i) for i in range(15)]))


@pytest.mark.parametrize("bad", ["level_len", "level_range", "level_float", "unlocked_len", "win_len", "win_long",
                                 "tol_value"])  # fmt: skip
def test_load_state_dict_validates(bad):
    """T5: a state of the wrong length, a level outside the widths, a window longer than WINDOW or holding a value
    other than 0/1 is refused (ValueError), and the curriculum is left as it was."""
    src = Curriculum()
    feed(src, 0, 10, 0.5, True)
    d = json.loads(json.dumps(src.state_dict()))
    if bad == "level_len":
        d["level"] = d["level"][:-1]
    elif bad == "level_range":
        d["level"][3] = len(WIDTHS)
    elif bad == "level_float":
        d["level"][3] = 1.5
    elif bad == "unlocked_len":
        d["unlocked"] = d["unlocked"] + [True]
    elif bad == "win_len":
        d["win"] = d["win"][:-1]
    elif bad == "win_long":
        d["win"][2] = [1] * (WINDOW + 1)
    else:
        d["tol"][0][0] = 2
    c = Curriculum()
    before = c.state_dict()
    with pytest.raises(ValueError, match="curriculum state"):
        c.load_state_dict(d)
    assert c.state_dict() == before
    c.load_state_dict(json.loads(json.dumps(src.state_dict())))  # the valid state loads
    assert c.state_dict() == src.state_dict()
