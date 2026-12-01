"""The hand replay buffer: window masks stop at episode ends, failure-focused windows end before terminations, the
held-out worlds are never sampled for training."""

import numpy as np

from supermimic_mlx.dex.buffer import DexReplay

FIELDS = {"t": ((), np.int32), "e": ((), np.int32), "done": ((), np.bool_), "terminated": ((), np.bool_), "valid": ((), np.bool_)}


def _filled(T=50, N=20, term_every=17):
    buf = DexReplay(T, N, FIELDS, holdout=0.2, seed=0)
    for t in range(T):
        term = np.zeros(N, bool)
        term[(np.arange(N) + t) % term_every == 0] = True
        buf.add(dict(t=np.full(N, t), e=np.arange(N), done=term, terminated=term, valid=np.ones(N, bool)))
    return buf


def test_windows_are_consecutive_and_masked_after_an_episode_end():
    buf = _filled()
    w = buf.sample(256, 8, keys=["t", "e"])
    assert (np.diff(w["t"], axis=1) == 1).all() and (w["e"] == w["e"][:, :1]).all()
    done = buf.data["done"][w["t"], w["e"]]
    for b in range(256):
        first = np.nonzero(done[b])[0]
        expect = np.ones(8)
        if len(first):
            expect[first[0] + 1 :] = 0  # the step that ends the episode still counts, the ones after it do not
        np.testing.assert_array_equal(w["mask"][b], expect)


def test_failure_windows_end_before_a_termination_and_importance_corrects_them():
    buf = _filled(T=200, term_every=97)
    w = buf.sample(8000, 8, failure_frac=0.25, failure_horizon=12, keys=["t", "e"])
    term = buf.data["terminated"]
    near = np.array([term[t : t + 12, e].any() for t, e in zip(w["t"][:, 0], w["e"][:, 0])])
    uniform = buf.sample(8000, 8, keys=["t", "e"])
    base = np.mean([term[t : t + 12, e].any() for t, e in zip(uniform["t"][:, 0], uniform["e"][:, 0])])
    assert abs(near.mean() - (base + 0.25 * (1 - base))) < 0.03  # a quarter of the windows from the failure pool
    imp = w["importance"][:, 0]
    assert (imp[near] < 1).all() and (imp[~near] > 1).all()  # over-sampled windows weigh less
    assert abs(np.mean(imp) - 1.0) < 0.05  # unbiased on average


def test_holdout_worlds_are_separate():
    buf = _filled()
    tr = buf.sample(500, 4, keys=["e"])["e"][:, 0]
    ho = buf.sample(500, 4, holdout=True, keys=["e"])["e"][:, 0]
    assert set(tr) <= set(buf.train_envs) and set(ho) <= set(buf.hold_envs) and not set(tr) & set(ho)
    s = buf.sample_starts(300, ["e"])
    assert set(s["e"]) <= set(buf.train_envs)


def test_recent_starts_come_from_the_newest_steps_only():
    buf = _filled(T=50)
    for _ in range(3):  # wrap the ring: the newest steps sit anywhere in storage
        buf.add(dict(t=np.full(20, 99), e=np.arange(20), done=np.zeros(20, bool), terminated=np.zeros(20, bool), valid=np.ones(20, bool)))
    s = buf.sample_starts(4000, ["t"], recent=3)
    assert (s["t"] == 99).all()
    s = buf.sample_starts(4000, ["t"], recent=0)  # 0: the whole buffer, as before
    assert len(np.unique(s["t"])) > 40


def test_imagination_starts_can_include_the_held_out_worlds():
    buf = _filled()
    buf.data["valid"][:, 3] = False  # a world with no valid rows is never drawn, held out or not
    held = set(buf.hold_envs)
    s = buf.sample_starts(4000, ["e", "valid"], holdout=True)
    assert set(s["e"]) & held and s["valid"].all() and 3 not in set(s["e"])
    assert not set(buf.sample_starts(4000, ["e"])["e"]) & held  # the default: training worlds only


def test_failure_pool_of_valid_terminations():
    """failure_valid_only (DexGO): a terminated but invalid record (an unstable world's, which the masks drop) puts no
    window into the failure pool; by default (the cube, the pen) every termination does, as before."""
    T, N = 40, 10
    for valid_only in (False, True):
        buf = DexReplay(T, N, FIELDS, holdout=0.2, seed=0, failure_valid_only=valid_only)
        for t in range(T):
            term, valid = np.full(N, t == 20), np.ones(N, bool)
            valid[::2] = t != 20  # at step 20 every world terminates, the even ones invalid
            buf.add(dict(t=np.full(N, t), e=np.arange(N), done=term, terminated=term, valid=valid))
        fail, pool = buf._failure_pool(8, 12, False)
        expect = buf.train_envs % 2 == 1 if valid_only else np.ones(len(buf.train_envs), bool)
        np.testing.assert_array_equal(fail.any(0), expect)
        assert (np.flatnonzero(fail.any(1)) == np.arange(9, 21)).all()  # windows starting 11 steps before step 20 on
        odd = np.mean(buf.sample(4000, 8, failure_frac=0.5, failure_horizon=12, keys=["e"])["e"][:, 0] % 2 == 1)
        base = np.mean(buf.train_envs % 2 == 1)  # a uniform draw's share of odd worlds
        # half the windows from the pool: only odd worlds in it with valid_only, all of them by default
        assert abs(odd - (0.5 * base + 0.5 * (1.0 if valid_only else base))) < 0.04, (valid_only, odd, base)
