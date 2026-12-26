"""
A simulated culture learns four bars of a sonata, and sleeps in between.

Two senses are pulsed at every step: which harmony it is, and which note
of the triplet. Nine groups of electrodes are nine keys, and the busiest
group is the key that is played. The feedback and the learning rule are
those of ``core.teaching``.

Between the lessons a culture sleeps or stays awake. In sleep all
electrodes fall silent and wake together, about once a second, as in
slow-wave sleep. In every active phase the culture runs through a few
steps of the music, and a share of what is new in these connections is
kept. **That sleep keeps memories is written into this model.** It is an
idea from the study of sleeping animals, not a finding of NeuroScope.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroscope.core.teaching import (
    BAD,
    GAIN_HZ,
    GOOD,
    RATE_HZ,
    STRONGEST,
    Culture,
)
from neuroscope.learning.piano import score

HARMONIES = ("C# minor", "A major", "D major", "G# seventh",
             "G# suspended", "G# major")
FINGERS = ("low", "middle", "high")
SENSE = tuple(range(8, 17))              # six harmonies, three fingers
PHRASE = score.right_hand()[:4 * score.BAR]
KEYS = tuple(sorted(set(PHRASE)))
GROUPS = tuple(tuple(range(32 + 3 * k, 35 + 3 * k)) for k in range(len(KEYS)))

ASLEEP, AWAKE = "honest feedback, sleep", "honest feedback, awake"
RANDOM, NONE = "random feedback, sleep", "no feedback, sleep"
CONDITIONS = (ASLEEP, AWAKE, RANDOM, NONE)
PARTS = 5

# invented values
PULSES = 4.0            # pulses on each of the two senses
WAVE_S = 1.2            # one slow wave: silent, then active
UP_S = 0.5
REPLAYED = 4            # steps of music in an active phase
FASTER = 6.0            # replay against playing
KEEPS = 0.05            # share of the new that one replayed step keeps
FORGETS = 0.6           # share of the new that is lost in every break


def harmony_of_steps() -> np.ndarray:
    """Which harmony each step of the phrase belongs to."""
    chords = [PHRASE[i:i + 3] for i in range(0, len(PHRASE), 3)]
    known = list(dict.fromkeys(chords))
    return np.repeat([known.index(c) for c in chords], 3)


def sense(step: np.ndarray) -> np.ndarray:
    """Pulses on the nine senses, for every culture."""
    step = np.asarray(step) % len(PHRASE)
    pulses = np.zeros((*step.shape, len(SENSE)))
    np.put_along_axis(pulses, harmony_of_steps()[step][..., None], PULSES, -1)
    np.put_along_axis(pulses, (len(HARMONIES) + step % 3)[..., None],
                      PULSES, -1)
    return pulses


@dataclass(frozen=True)
class Practice:
    lessons: int = 4
    rounds: int = 30           # times through the phrase in a lesson
    sleep_s: float = 60.0
    cultures: int = 16
    learning: float = 0.003
    seed: int = 1

    def check(self) -> "Practice":
        limits = {"lessons": (2, 8), "rounds": (5, 100),
                  "sleep_s": (0, 600), "cultures": (2, 40),
                  "learning": (0, 0.05), "seed": (0, 1_000_000)}
        for name, (low, high) in limits.items():
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"The setting {name} must be between "
                                 f"{low:g} and {high:g}.")
        return self


class Pianists(Culture):
    """Cultures side by side. New connections are kept apart from old ones."""

    def __init__(self, count: int, rng: np.random.Generator) -> None:
        self.rng = rng
        self.groups = [tuple(g) for g in GROUPS]
        self.motor = [c for group in GROUPS for c in group]
        self.moves, self.size = len(KEYS), len(GROUPS[0])
        self.weights = rng.uniform(
            0.2, 0.4, (count, len(SENSE), len(self.motor))) * STRONGEST
        self.old = self.weights.copy()
        self.recent = np.zeros_like(self.weights)

    def rest(self) -> None:
        """A break: part of what is new is forgotten."""
        self.weights = self.old + (1 - FORGETS) * (self.weights - self.old)
        self.recent[:] = 0

    def sleep(self, seconds: float) -> list[dict[str, object]]:
        """Slow waves with replay. Returns what the first culture did."""
        seen = []
        rows = np.arange(len(self.weights))
        for wave in range(int(seconds / WAVE_S)):
            begin = self.rng.integers(0, len(PHRASE), len(rows))
            for n in range(REPLAYED):
                pulses = sense(begin + n)
                expected = RATE_HZ * UP_S / REPLAYED + GAIN_HZ / 10 * (
                    np.einsum("cs,csm->cm", pulses, self.weights))
                spikes = self.rng.poisson(expected)
                new = self.weights - self.old
                self.old += KEEPS * (pulses > 0)[:, :, None] * new
                seen.append({
                    "time_s": round(wave * WAVE_S + WAVE_S - UP_S
                                    + n * score.STEP_S / FASTER, 3),
                    "step": int(begin[0] + n) % len(PHRASE),
                    "key": int(self.decide(spikes)[0]),
                    "spikes": spikes[0].tolist(),
                })
        return seen


@dataclass(frozen=True)
class Played:
    practice: Practice
    scores: pd.DataFrame
    takes: dict[str, list[dict[str, object]]]     # first culture: before, after
    sleep: list[dict[str, object]]
    connections: dict[str, np.ndarray]            # sense x key

    def level(self, condition: str, last: bool = True) -> pd.Series:
        """Right notes of each culture at one end of the practice."""
        part = self.scores[self.scores["condition"] == condition]
        place = part["place"].max() if last else part["place"].min()
        return part[part["place"] == place].set_index("culture")["score"]

    def kept(self, condition: str) -> float:
        """Change over the breaks: first part of a lesson against the last
        part of the one before, in points."""
        part = self.scores[self.scores["condition"] == condition]
        wide = part.pivot(index="culture", columns="place", values="score")
        gaps = [wide[n] - wide[n - 1]
                for n in range(PARTS, self.practice.lessons * PARTS, PARTS)]
        return float(np.mean(gaps))


def practise(plan: Practice,
             progress: Callable[[float], None] = lambda share: None) -> Played:
    """All four groups practise. They start as twins."""
    plan.check()
    steps, count = plan.rounds * len(PHRASE), plan.cultures
    target = np.array([KEYS.index(n) for n in PHRASE])
    total = plan.lessons * steps
    share = np.zeros(total)          # right notes of the first group
    rows, takes, sleep, connections = [], {}, [], {}
    for number, condition in enumerate(CONDITIONS):
        culture = Pianists(count, np.random.default_rng([plan.seed, 2]))
        luck = np.random.default_rng([plan.seed, 3, number])
        first = condition == ASLEEP
        if first:
            connections["before"] = _by_key(culture)
        so_far = np.array([1.0, len(KEYS)])
        for lesson in range(plan.lessons):
            if lesson:
                if condition != AWAKE:
                    night = culture.sleep(plan.sleep_s)
                    sleep = night if first else sleep
                culture.rest()
            right = np.zeros((PARTS, count))
            for step in range(steps):
                here = lesson * steps + step
                pulses = sense(np.full(count, step))
                spikes = culture.fire(pulses, score.STEP_S)
                key = culture.decide(spikes)
                good = key == target[step % len(PHRASE)]
                if first:
                    so_far += [good.sum(), count]
                    share[here] = so_far[0] / so_far[1]
                    end = "before" if here < len(PHRASE) else (
                        "after" if here >= total - len(PHRASE) else None)
                    if end:
                        takes.setdefault(end, []).append({
                            "time_s": round(step % len(PHRASE)
                                            * score.STEP_S, 3),
                            "step": step % len(PHRASE), "key": int(key[0]),
                            "spikes": spikes[0].tolist()})
                right[step * PARTS // steps] += good
                if condition == NONE:
                    continue
                coin = good if condition != RANDOM else (
                    luck.random(count) < share[here])
                culture.feel(np.where(coin, GOOD, BAD) * _surprise(
                    coin, share[here]), plan.learning)
            rows += [(condition, c, lesson + 1, lesson * PARTS + p,
                      100 * right[p, c] / (steps / PARTS))
                     for p in range(PARTS) for c in range(count)]
            progress((number * plan.lessons + lesson + 1)
                     / (len(CONDITIONS) * plan.lessons))
        if first:
            connections["after"] = _by_key(culture)
    scores = pd.DataFrame(rows, columns=["condition", "culture", "lesson",
                                         "place", "score"])
    return Played(plan, scores, takes, sleep, connections)


def _surprise(good: np.ndarray, expected: float) -> np.ndarray:
    """Rare outcomes teach more: a hit counts much while hits are rare."""
    return np.where(good, 1 - expected, expected)


def _by_key(culture: Pianists) -> np.ndarray:
    shape = (len(SENSE), culture.moves, culture.size)
    return culture.weights[0].reshape(shape).mean(axis=2)
