"""
Teaching a simulated culture to play a game.

The set-up follows published work with living cultures (DishBrain, and the
embodied neurocomputation framework of Cortical Labs). None of their code is
used here:

1. What happens in the game reaches eight sensory electrodes as pulses.
2. The network fires. Its motor electrodes are read out in one group per move.
3. The busiest group decides the move.
4. The outcome comes back as stimulation: an orderly burst after a good move,
   noise after a bad one.

**The network is simulated and its way of learning is built in.** Connections
from sensory to motor electrodes grow when they were busy before an orderly
burst, and shrink when they were busy before noise. That is a textbook rule,
REINFORCE, for random spikes. Living cells may work in another way, and a
result here says nothing about them.

Two of the games are about quantum physics (``core.quantum``). The network
learns a task, not physics, and nothing in it or in a neuron is quantum here.

Two controls play the same game. One gets feedback that has nothing to do
with its moves, the other gets none. Only what goes beyond them is learning.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from neuroscope.core import quantum

SENSE = tuple(range(8, 16))    # one column of the CL1 array
TAUGHT, SCRAMBLED, SILENT = "taught", "random feedback", "no feedback"
CONDITIONS = (TAUGHT, SCRAMBLED, SILENT)
BLOCKS = 10
GOOD, BAD = 1, -1

# Invented values, chosen so that a lesson of a few minutes shows learning.
RATE_HZ = 4.0          # motor spikes per second without input
GAIN_HZ = 9.0          # more spikes for each pulse and full connection
STRONGEST = 1.0        # connections stay between 0 and this
MEMORY = 0.8           # how much of the recent activity is remembered per step


def motor_groups(moves: int) -> list[tuple[int, ...]]:
    """Electrodes that are read out for each move."""
    rows = {2: ((0, 1, 2), (5, 6, 7)), 3: ((0, 1), (3, 4), (6, 7))}[moves]
    return [tuple(8 * c + r for c in (4, 5, 6) for r in rows[m])
            for m in range(moves)]


class DoubleSlit:
    """
    Was the path of the electrons watched? Only the screen can tell.

    Twelve electrons cross two slits one by one. Each of the eight senses is
    one zone of the screen and gets pulses for the electrons that landed there.
    Stripes mean that nobody watched. The physics is in ``core.quantum``.
    """

    name = "Double slit"
    moves = ("stripes", "no stripes")
    step_s = 0.5
    electrons = 12
    score_name = "Right answers"

    def __init__(self, count: int, rng: np.random.Generator) -> None:
        self.count, self.rng = count, rng
        self._shoot()

    def _shoot(self) -> None:
        shape = (self.count, self.electrons)
        self.watched = self.rng.random(self.count) < 0.5
        both = [quantum.land(self.rng, shape, w) for w in (0.0, 1.0)]
        self.landed = np.where(self.watched[:, None], both[1], both[0])

    def sense(self) -> np.ndarray:
        return quantum.zones(self.landed) * 1.0

    def act(self, move: np.ndarray) -> np.ndarray:
        right = (move == 1) == self.watched
        self._shoot()
        return np.where(right, GOOD, BAD)

    def picture(self, n: int = 0) -> list[float]:
        return [int(self.watched[n]), *self.landed[n].round(3).tolist()]


class QubitLock:
    """
    A lock that opens only if a qubit answers "up".

    The qubit starts at one of eight angles, and the senses say which one. The
    network can turn it by 45 degrees to either side, or measure it. Measuring
    gives an answer by chance, more likely up the closer the qubit points to
    up, and uses the qubit up. So it pays to turn first.
    """

    name = "Unlock the qubit"
    moves = ("turn left", "measure", "turn right")
    step_s = 0.5
    turn_deg = 45
    score_name = "Good moves"

    def __init__(self, count: int, rng: np.random.Generator) -> None:
        self.count, self.rng = count, rng
        self.place = rng.integers(0, 8, count)     # steps clockwise from up
        self.opened = np.zeros(count, dtype=int)
        self.measured = np.zeros(count, dtype=int)

    def sense(self) -> np.ndarray:
        pulses = np.zeros((self.count, len(SENSE)))
        pulses[np.arange(self.count), self.place] = 4.0
        return pulses

    def act(self, move: np.ndarray) -> np.ndarray:
        """Good: the answer up, or a turn that brings the qubit closer to it."""
        ask = move == 1
        up = quantum.measure(self.rng, self.place * self.turn_deg)
        after = (self.place + np.where(ask, 0, move - 1)) % 8
        away, before = (np.minimum(p, 8 - p) for p in (after, self.place))
        good = np.where(ask, up, away < before)
        self.opened += ask & up
        self.measured += ask
        fresh = self.rng.integers(0, 8, self.count)
        self.place = np.where(ask, fresh, after)
        return np.where(good, GOOD, BAD)

    def picture(self, n: int = 0) -> list[float]:
        return [int(self.place[n]), int(self.opened[n]),
                int(self.measured[n])]


class Food:
    """Find food by its smell on a small field, as a worm would."""

    name = "Find the food"
    moves = ("left", "forward", "right")
    step_s = 0.5
    size = 7
    score_name = "Good moves"
    _ahead = np.array([(0, 1), (1, 0), (0, -1), (-1, 0)])

    def __init__(self, count: int, rng: np.random.Generator) -> None:
        self.count, self.rng = count, rng
        self.at = np.full((count, 2), self.size // 2)
        self.turn = rng.integers(0, 4, count)
        self.food = np.zeros((count, 2), dtype=int)
        self.eaten = np.zeros(count, dtype=int)
        self._place(np.ones(count, dtype=bool))

    def _place(self, who: np.ndarray) -> None:
        while who.any():
            self.food[who] = self.rng.integers(0, self.size, (who.sum(), 2))
            who = who & (self.food == self.at).all(axis=1)

    def _bearing(self) -> np.ndarray:
        """Eighths of a circle from straight ahead to the food, clockwise."""
        away = self.food - self.at
        angle = np.arctan2(away[:, 0], away[:, 1]) - self.turn * np.pi / 2
        return np.round(angle / (np.pi / 4)).astype(int) % 8

    def sense(self) -> np.ndarray:
        pulses = np.zeros((self.count, len(SENSE)))
        pulses[np.arange(self.count), self._bearing()] = 4.0
        return pulses

    def act(self, move: np.ndarray) -> np.ndarray:
        """A move is good if it points or brings the walker to the food."""
        bearing = (self._bearing() + 4) % 8 - 4
        good = np.where(
            move == 1, np.abs(bearing) <= 1,
            np.where(move == 0, bearing <= -2, (bearing >= 2) | (bearing == -4)),
        )
        self.turn = (self.turn + move - 1) % 4
        walk = move == 1
        self.at[walk] = np.clip(
            self.at[walk] + self._ahead[self.turn[walk]], 0, self.size - 1
        )
        found = (self.at == self.food).all(axis=1)
        self.eaten += found
        self._place(found)
        return np.where(good, GOOD, BAD)

    def picture(self, n: int = 0) -> list[float]:
        return [*self.at[n].tolist(), int(self.turn[n]),
                *self.food[n].tolist(), int(self.eaten[n])]


class Shapes:
    """Say which of three shapes is shown, although some dots are wrong."""

    name = "Tell shapes apart"
    moves = ("cross", "ring", "bar")
    step_s = 0.5
    wrong = 0.12
    score_name = "Right answers"
    # Eight dots around the middle of a 3 x 3 picture, clockwise from the top.
    shapes = np.array([
        (1, 0, 1, 0, 1, 0, 1, 0), (0, 1, 0, 1, 0, 1, 0, 1),
        (1, 1, 0, 0, 1, 1, 0, 0),
    ])

    def __init__(self, count: int, rng: np.random.Generator) -> None:
        self.count, self.rng = count, rng
        self._show()

    def _show(self) -> None:
        self.answer = self.rng.integers(0, len(self.shapes), self.count)
        flip = self.rng.random((self.count, 8)) < self.wrong
        self.dots = self.shapes[self.answer] ^ flip

    def sense(self) -> np.ndarray:
        return self.dots * 1.0

    def act(self, move: np.ndarray) -> np.ndarray:
        right = move == self.answer
        self._show()
        return np.where(right, GOOD, BAD)

    def picture(self, n: int = 0) -> list[float]:
        return [*self.dots[n].tolist(), int(self.answer[n])]


GAMES = {game.name: game for game in (DoubleSlit, QubitLock, Food, Shapes)}


@dataclass(frozen=True)
class Lesson:
    game: str = DoubleSlit.name
    minutes: float = 10.0
    cultures: int = 16         # simulated networks in each group
    learning: float = 0.005    # how much one feedback can change
    seed: int = 1


@dataclass(frozen=True)
class Played:
    """What came of a lesson."""

    lesson: Lesson
    scores: pd.DataFrame       # condition, culture, block, minute, score
    replays: dict[str, dict]
    connections: dict[str, np.ndarray]   # sense x move, before and after

    def summary(self) -> pd.DataFrame:
        """First and last tenth of the lesson, for every group."""
        rows = []
        for condition, part in self.scores.groupby("condition", sort=False):
            wide = part.pivot(index="culture", columns="block", values="score")
            first, last = wide.iloc[:, 0], wide.iloc[:, -1]
            rows.append({
                "condition": condition, "first": first.mean(),
                "last": last.mean(), "lowest": last.min(),
                "highest": last.max(),
                "improved": int((last > first).sum()), "cultures": len(wide),
            })
        return pd.DataFrame(rows).set_index("condition")

    def to_json(self) -> str:
        return json.dumps({
            "lesson": asdict(self.lesson),
            "scores": self.scores.round(2).to_dict("split", index=False),
            "replays": self.replays,
            "connections": {
                k: v.round(3).tolist() for k, v in self.connections.items()
            },
        }, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "Played":
        data = json.loads(text)
        return cls(
            Lesson(**data["lesson"]), pd.DataFrame(**data["scores"]),
            data["replays"],
            {k: np.array(v) for k, v in data["connections"].items()},
        )


def check(lesson: Lesson) -> None:
    if lesson.game not in GAMES:
        raise ValueError(f"There is no game called {lesson.game!r}.")
    if not 1 <= lesson.minutes <= 60:
        raise ValueError("A lesson takes 1 to 60 minutes.")
    if not 2 <= lesson.cultures <= 60:
        raise ValueError("A group has 2 to 60 cultures.")
    if not 0 <= lesson.learning <= 0.2:
        raise ValueError("The strength of learning lies between 0 and 0.2.")


class Culture:
    """Simulated networks side by side, each with its own connections."""

    def __init__(self, count: int, moves: int, rng: np.random.Generator):
        self.rng = rng
        self.groups = motor_groups(moves)
        self.motor = [c for group in self.groups for c in group]
        self.moves, self.size = moves, len(self.groups[0])
        self.weights = rng.uniform(
            0.35, 0.65, (count, len(SENSE), len(self.motor))
        ) * STRONGEST
        self.recent = np.zeros_like(self.weights)

    def fire(self, pulses: np.ndarray, step_s: float) -> np.ndarray:
        """Motor spikes of one step, for every culture and electrode."""
        expected = RATE_HZ * step_s + GAIN_HZ / 10 * np.einsum(
            "cs,csm->cm", pulses, self.weights
        )
        spikes = self.rng.poisson(expected)
        self.recent = MEMORY * self.recent + (
            pulses[:, :, None] * (spikes - expected)[:, None, :]
        )
        return spikes

    def decide(self, spikes: np.ndarray) -> np.ndarray:
        """The busiest group wins. A draw is settled at random."""
        counts = spikes.reshape(len(spikes), self.moves, self.size).sum(2)
        return (counts + self.rng.random(counts.shape) * 0.5).argmax(1)

    def feel(self, feedback: np.ndarray, strength: float) -> None:
        self.weights = np.clip(
            self.weights + strength * feedback[:, None, None] * self.recent,
            0, STRONGEST,
        )
        self.recent[feedback != 0] = 0


def teach(lesson: Lesson) -> Played:
    """Play the whole lesson with all three groups."""
    check(lesson)
    kind = GAMES[lesson.game]
    steps = int(lesson.minutes * 60 / kind.step_s)
    count = lesson.cultures
    rows, replays, connections = [], {}, {}
    share = np.full(steps, 0.5)    # good outcomes among the taught, over time
    for number, condition in enumerate(CONDITIONS):
        game = kind(count, np.random.default_rng([lesson.seed, 1]))
        culture = Culture(
            count, len(kind.moves), np.random.default_rng([lesson.seed, 2])
        )
        luck = np.random.default_rng([lesson.seed, 3, number])
        good = np.zeros((BLOCKS, count))
        all_ = np.zeros((BLOCKS, count))
        length = min(steps // 3, int(24 / kind.step_s))
        if condition == TAUGHT:
            connections["before"] = _by_move(culture)
        frames: list[dict] = []
        so_far = np.array([1.0, 2.0])
        for step in range(steps):
            keep = condition == TAUGHT and (
                step < length or step >= steps - length
            )
            picture = game.picture() if keep else None
            pulses = game.sense()
            spikes = culture.fire(pulses, kind.step_s)
            move = culture.decide(spikes)
            outcome = game.act(move)
            block = step * BLOCKS // steps
            good[block] += outcome == GOOD
            all_[block] += outcome != 0
            if condition == TAUGHT:
                feedback = outcome
                so_far += [(outcome == GOOD).sum(), (outcome != 0).sum()]
                share[step] = so_far[0] / so_far[1]
            elif condition == SCRAMBLED:
                # As many good and bad ones, but at random.
                coin = np.where(luck.random(count) < share[step], GOOD, BAD)
                feedback = np.where(outcome != 0, coin, 0)
            else:
                feedback = np.zeros(count, dtype=int)
            culture.feel(feedback, lesson.learning)
            if keep:
                frames.append({
                    "game": picture, "pulses": pulses[0].round(1).tolist(),
                    "spikes": spikes[0].tolist(), "move": int(move[0]),
                    "outcome": int(outcome[0]),
                })
        if condition == TAUGHT:
            connections["after"] = _by_move(culture)
            replays = {"before": frames[:length], "after": frames[-length:]}
        score = 100 * good / np.maximum(all_, 1)
        rows += [
            (condition, c, b, (b + 0.5) * lesson.minutes / BLOCKS, score[b, c])
            for b in range(BLOCKS) for c in range(count)
        ]
    scores = pd.DataFrame(
        rows, columns=["condition", "culture", "block", "minute", "score"]
    )
    return Played(lesson, scores, replays, connections)


def _by_move(culture: Culture) -> np.ndarray:
    """Mean connection of the first culture from each sense to each move."""
    shape = (len(SENSE), culture.moves, culture.size)
    return culture.weights[0].reshape(shape).mean(axis=2)
