"""Replay buffer of simulator transitions for the hand tasks, laid out as (time, world) in host (unified) memory.

Each step stores one record per world (any set of named fields). Windows never cross an episode end: transition j of
a window counts (mask 1) only while no earlier transition of it ended an episode. A share of the world-model
windows ends near a real termination (failure-focused sampling); their importance weight undoes the mixture for the
termination head's loss (failure_valid_only: only the terminations of valid records count; DexGO's unstable worlds
leave terminated but invalid records, which the masks drop). A fixed share of worlds is held out for the world model's
validation loss.
"""

from __future__ import annotations

import numpy as np


class DexReplay:
    def __init__(self, T: int, N: int, fields: dict[str, tuple[tuple, np.dtype]], holdout: float = 0.1, seed: int = 0,
                 failure_valid_only: bool = False):  # fmt: skip
        self.T, self.N = T, N
        self.failure_valid_only = failure_valid_only
        self.fields = fields
        self.data = {k: np.zeros((T, N) + tuple(s), dt) for k, (s, dt) in fields.items()}
        for k in ("done", "terminated", "valid"):
            assert k in self.data, f"the buffer needs a '{k}' field"
        self.ptr, self.size = 0, 0
        self.rng = np.random.default_rng(seed + 4242)
        n_hold = int(round(N * holdout))
        perm = self.rng.permutation(N)
        self.hold_envs, self.train_envs = np.sort(perm[:n_hold]), np.sort(perm[n_hold:])

    def add(self, rec: dict) -> None:
        for k in self.fields:
            self.data[k][self.ptr] = rec[k]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: np.ndarray) -> np.ndarray:
        """Age-ordered time index (0 = oldest) -> storage row."""
        return (self.ptr - self.size + age) % self.T

    def _failure_pool(self, k: int, horizon: int, holdout: bool):
        """Windows (start age, env column) with a real termination (failure_valid_only: of a valid record) within
        `horizon` steps of their start (inside the window or after it), recomputed when the buffer has changed."""
        key = (k, horizon, holdout, self.ptr, self.size)
        if getattr(self, "_pool_key", None) != key:
            envs = self.hold_envs if holdout else self.train_envs
            rows = self._row(np.arange(self.size))
            term = self.data["terminated"][rows][:, envs]
            if self.failure_valid_only:
                term = term & self.data["valid"][rows][:, envs]
            term = term.astype(np.int32)
            cum = np.concatenate((np.zeros((1, len(envs)), np.int32), np.cumsum(term, 0)))
            starts = np.arange(self.size - k + 1)
            ends = np.minimum(starts + horizon, self.size)
            fail = (cum[ends] - cum[starts]) > 0  # (count, E)
            self._pool_key, self._pool = key, (fail, np.flatnonzero(fail))
        return self._pool

    def sample(self, B: int, k: int, holdout: bool = False, failure_frac: float = 0.0, failure_horizon: int = 16,
               keys=None, rng: np.random.Generator | None = None) -> dict:  # fmt: skip
        """B windows of k steps: arrays (B, k, ...), 'mask' (B, k) and 'importance' (B, k). A share failure_frac of
        the windows comes from the failure pool; importance = 1 / (total * mixture probability of the window).
        rng: the draws' generator (default: the buffer's; a diagnostic passes its own so it does not shift training's)."""
        rng = self.rng if rng is None else rng
        envs = self.hold_envs if holdout else self.train_envs
        n_win = self.size - k + 1
        assert n_win > 0, "buffer shorter than a window"
        E = len(envs)
        total = n_win * E
        ids = rng.integers(0, total, B)
        importance = np.ones(B, np.float32)
        if failure_frac > 0:
            fail, pool = self._failure_pool(k, failure_horizon, holdout)
            n_draw = int(B * failure_frac)
            if n_draw and len(pool):
                ids[:n_draw] = pool[rng.integers(0, len(pool), n_draw)]
            ids = rng.permutation(ids)
            q = n_draw / B if len(pool) else 0.0
            prob = (1 - q) / total + q * fail.reshape(-1)[ids] / max(len(pool), 1)
            importance = (1.0 / (total * prob)).astype(np.float32)
        t0, env = ids // E, envs[ids % E]
        rows = self._row(t0[:, None] + np.arange(k))
        e = np.broadcast_to(env[:, None], rows.shape)
        keys = keys or [f for f in self.fields if f not in ("done", "valid")]
        out = {key: self.data[key][rows, e] for key in keys}
        done = self.data["done"][rows, e].astype(np.float32)
        valid = self.data["valid"][rows, e].astype(np.float32)
        cont = np.concatenate((np.ones((B, 1), np.float32), 1 - done[:, :-1]), -1) * valid
        out["mask"] = np.cumprod(cont, -1)
        out["importance"] = np.broadcast_to(importance[:, None], (B, k)).copy()
        out["env"] = env
        return out

    def sample_starts(self, B: int, keys, recent: int = 0, holdout: bool = False) -> dict:
        """B single records from finite transitions of the training worlds; ``recent`` > 0: from the newest ``recent``
        steps only (0: the whole buffer); ``holdout``: from every world, the held-out ones included (upstream)."""
        lo = max(0, self.size - recent) if recent > 0 else 0
        for _ in range(8):
            age = self.rng.integers(lo, self.size, B)
            if holdout:
                env = self.rng.integers(0, self.N, B)
            else:
                env = self.train_envs[self.rng.integers(0, len(self.train_envs), B)]
            rows = self._row(age)
            ok = self.data["valid"][rows, env].astype(bool)
            if ok.all():
                break
            good = np.nonzero(ok)[0]
            if len(good):
                fill = good[self.rng.integers(0, len(good), (~ok).sum())]
                age[~ok], env[~ok] = age[fill], env[fill]
                rows = self._row(age)
                break
        out = {k: self.data[k][rows, env] for k in keys}
        out["env"] = env
        return out
