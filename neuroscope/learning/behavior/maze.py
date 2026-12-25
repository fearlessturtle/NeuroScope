"""
Navigation: find the target between obstacles.

A walker stands on a small field with walls. A scent spreads from the target
through the open cells, so its strength falls with the length of the way and
not with the straight distance. The network feels in which of four directions
the scent is strongest, and whether the target is near or far. It is told
whether each move was good.
"""

from __future__ import annotations

from collections import deque
from functools import cache

import numpy as np

from neuroscope.core.teaching import BAD, GOOD, SENSE

# # is an obstacle.
PLAN = (
    "........",
    ".##..#..",
    ".#...#..",
    "...#....",
    "..##..#.",
    ".....##.",
    ".#......",
    ".#..#...",
)
NEAR = 4


def free() -> np.ndarray:
    """True where a cell is open, as column x row from the bottom."""
    return np.array([[c == "." for c in row] for row in PLAN[::-1]]).T


@cache
def distances() -> np.ndarray:
    """Steps from every cell to every target. -1 where there is no way."""
    open_, size = free(), len(PLAN)
    found = np.full((size,) * 4, -1)
    for tx, ty in zip(*np.nonzero(open_)):
        found[tx, ty, tx, ty] = 0
        queue = deque([(tx, ty)])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                a, b = x + dx, y + dy
                if (0 <= a < size and 0 <= b < size and open_[a, b]
                        and found[tx, ty, a, b] < 0):
                    found[tx, ty, a, b] = found[tx, ty, x, y] + 1
                    queue.append((a, b))
    return found


class Maze:
    """The same way of playing as the games in ``core.teaching``."""

    name = "Navigation"
    moves = ("left", "forward", "right")
    step_s = 0.5
    size = len(PLAN)
    score_name = "Good moves"
    walls = np.argwhere(~free()).tolist()
    _ahead = np.array([(0, 1), (1, 0), (0, -1), (-1, 0)])

    def __init__(self, count: int, rng: np.random.Generator) -> None:
        self.count, self.rng = count, rng
        self.cells = np.argwhere(free())
        self.way = distances()
        self.at = self.cells[rng.integers(0, len(self.cells), count)]
        self.turn = rng.integers(0, 4, count)
        self.target = np.zeros((count, 2), dtype=int)
        self.found = np.zeros(count, dtype=int)
        self.bumps = np.zeros(count, dtype=int)
        self.shortest = np.zeros(count)     # steps that were needed so far
        self.walked = np.zeros(count)       # steps that were taken for them
        self._since = np.zeros(count)
        self._need = np.zeros(count)
        self._place(np.ones(count, dtype=bool))

    def _place(self, who: np.ndarray) -> None:
        new = who.copy()
        while who.any():
            pick = self.rng.integers(0, len(self.cells), int(who.sum()))
            self.target[who] = self.cells[pick]
            who = who & (self.target == self.at).all(axis=1)
        self._need[new] = self._left()[new]
        self._since[new] = 0

    def _left(self, place: np.ndarray | None = None) -> np.ndarray:
        """Steps from a place to the target. -1 for walls and outside."""
        p = self.at if place is None else place
        inside = ((p >= 0) & (p < self.size)).all(axis=1)
        q = np.clip(p, 0, self.size - 1)
        steps = self.way[self.target[:, 0], self.target[:, 1], q[:, 0], q[:, 1]]
        return np.where(inside, steps, -1)

    def _best(self) -> np.ndarray:
        """Direction of the shortest way: 0 ahead, 1 right, 2 behind, 3 left."""
        steps = np.stack([
            self._left(self.at + self._ahead[(self.turn + d) % 4])
            for d in range(4)
        ], axis=1)
        return np.where(steps < 0, 10_000, steps).argmin(axis=1)

    def sense(self) -> np.ndarray:
        pulses = np.zeros((self.count, len(SENSE)))
        near = self._left() <= NEAR
        pulses[np.arange(self.count), self._best() + 4 * ~near] = 4.0
        return pulses

    def act(self, move: np.ndarray) -> np.ndarray:
        """Good: a step on a shortest way, or a turn towards it."""
        best = self._best()
        good = np.where(move == 1, best == 0,
                        np.where(move == 0, best >= 2,
                                 (best == 1) | (best == 2)))
        self.turn = (self.turn + move - 1) % 4
        ahead = self.at + self._ahead[self.turn]
        walk = move == 1
        clear = self._left(ahead) >= 0
        self.bumps += walk & ~clear
        self.at = np.where((walk & clear)[:, None], ahead, self.at)
        # Only walking is compared with the shortest way, not turning.
        self._since += walk
        there = (self.at == self.target).all(axis=1)
        self.found += there
        self.shortest += np.where(there, self._need, 0)
        self.walked += np.where(there, self._since, 0)
        self._place(there)
        return np.where(good, GOOD, BAD)

    def picture(self, n: int = 0) -> list[float]:
        return [*self.at[n].tolist(), int(self.turn[n]),
                *self.target[n].tolist(), int(self.found[n])]
