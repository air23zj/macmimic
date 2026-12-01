# SPDX-License-Identifier: Apache-2.0
"""DexGO's curriculum (arXiv 2611.36195, implemented from the paper's description; DexGO has released no code).

Each of the 15 tasks has a kernel width that tightens through WIDTHS as the task is mastered: the level goes up one
when the success rate (E_t < sigma held for 5 steps) over the last WINDOW goals at the current width is strictly above
ETA. A task is learned once its width is below LEARNED_BELOW. Only the single-letter tasks start unlocked; a
combination unlocks when every nonempty subset one letter smaller is learned. A task is sampled with weight
w = unlocked x (1 - p), p being its success rate at the fixed tolerance E_t < TOLERANCE over its last WINDOW goals at
any width (plan Call 6). Pure bookkeeping: NumPy only, the rng is passed in.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .goals import TASKS

WIDTHS = (10.0, 8.0, 6.4, 5.12, 4.1, 3.28, 2.62, 2.0, 1.4, 1.0, 0.7, 0.5)
ETA = 0.4
WINDOW = 400
LEARNED_BELOW = 2.0
TOLERANCE = 1.0


class Curriculum:
    def __init__(self, tasks=TASKS):
        self.tasks = tuple(tasks)
        n = len(self.tasks)
        self.level = np.zeros(n, np.int64)
        self.unlocked = np.array([len(t) == 1 for t in self.tasks], bool)
        self._win = [deque(maxlen=WINDOW) for _ in range(n)]  # success at the current width
        self._tol = [deque(maxlen=WINDOW) for _ in range(n)]  # success at TOLERANCE, any width
        # for each task, the indices of its subsets one letter smaller
        index = {t: i for i, t in enumerate(self.tasks)}
        self._parts = [[index[t[:k] + t[k + 1 :]] for k in range(len(t))] if len(t) > 1 else [] for t in self.tasks]

    def width(self, i) -> float:
        return WIDTHS[int(self.level[i])]

    def widths(self) -> np.ndarray:
        """(n_tasks,) float32: every task's current width (imagination's kernel widths, DexGoLearner.widths)."""
        return np.array([WIDTHS[int(v)] for v in self.level], np.float32)

    def learned(self, i) -> bool:
        return WIDTHS[int(self.level[i])] < LEARNED_BELOW

    def p(self) -> np.ndarray:
        return np.array([float(np.mean(d)) if d else 0.0 for d in self._tol])

    def weights(self) -> np.ndarray:
        return self.unlocked * (1.0 - self.p())

    def sample(self, n, rng) -> np.ndarray:
        w = self.weights()
        if w.sum() <= 0:
            w = self.unlocked.astype(float)
        return rng.choice(len(self.tasks), size=n, p=w / w.sum())

    def report(self, task, level, success, success_tol) -> None:
        self._tol[task].append(bool(success_tol))
        if int(level) != int(self.level[task]):
            return
        win = self._win[task]
        win.append(bool(success))
        # strictly above ETA, in integers (161 of 400 steps, 160 does not)
        if len(win) == WINDOW and sum(win) > ETA * WINDOW:
            self.level[task] = min(self.level[task] + 1, len(WIDTHS) - 1)
            win.clear()
            self._unlock()

    def _unlock(self) -> None:
        learned = [self.learned(i) for i in range(len(self.tasks))]
        for i, parts in enumerate(self._parts):
            if parts and not self.unlocked[i] and all(learned[j] for j in parts):
                self.unlocked[i] = True

    def summary(self) -> dict:
        return dict(
            unlocked=[t for t, u in zip(self.tasks, self.unlocked) if u],
            learned=[t for i, t in enumerate(self.tasks) if self.learned(i)],
            widths={t: self.width(i) for i, t in enumerate(self.tasks)},
        )

    def state_dict(self) -> dict:
        return dict(
            tasks=list(self.tasks),
            level=[int(x) for x in self.level],
            unlocked=[bool(x) for x in self.unlocked],
            win=[[int(x) for x in d] for d in self._win],
            tol=[[int(x) for x in d] for d in self._tol],
        )

    def load_state_dict(self, d) -> None:
        """The state of state_dict(), checked first (ValueError, the curriculum unchanged): the same task list, one
        level in 0..len(WIDTHS) - 1, one unlocked flag and two windows of at most WINDOW 0/1 outcomes per task."""
        if tuple(d["tasks"]) != self.tasks:
            raise ValueError("curriculum state is for a different task list")
        n = len(self.tasks)
        for k in ("level", "unlocked", "win", "tol"):
            if len(d[k]) != n:
                raise ValueError(f"curriculum state: {len(d[k])} {k} entries for {n} tasks")
        if any(int(v) != v or not 0 <= v < len(WIDTHS) for v in d["level"]):
            raise ValueError(f"curriculum state: levels {list(d['level'])} outside 0..{len(WIDTHS) - 1}")
        for k in ("win", "tol"):
            if any(len(w) > WINDOW or any(x not in (0, 1) for x in w) for w in d[k]):
                raise ValueError(f"curriculum state: {k} windows must hold at most {WINDOW} 0/1 outcomes")
        self.level = np.array(d["level"], np.int64)
        self.unlocked = np.array(d["unlocked"], bool)
        self._win = [deque((bool(x) for x in w), maxlen=WINDOW) for w in d["win"]]
        self._tol = [deque((bool(x) for x in w), maxlen=WINDOW) for w in d["tol"]]
