"""Stimulus patterns: which electrodes get a pulse, and when."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from neuroscope.integrations.cortical_labs.layout import (
    CHANNEL_COUNT,
    MAX_CURRENT_UA,
    MAX_PHASE_CHARGE_NC,
    NOT_STIMULABLE,
    PULSE_STEP_US,
)

# Programs for the CL API decide 100 times per second.
STEP_MS = 10
LONGEST_MS = 1_000
USABLE = tuple(c for c in range(CHANNEL_COUNT) if c not in NOT_STIMULABLE)


@dataclass(frozen=True)
class Stimulus:
    """
    Pulses at ``(offset in ms, electrodes)``. All are charge-balanced and
    alike: ``pulse_us`` for each of two phases, at ``current_ua``.
    """

    name: str
    pulses: tuple[tuple[int, tuple[int, ...]], ...]
    current_ua: float = 1.0
    pulse_us: int = 160

    @property
    def channels(self) -> tuple[int, ...]:
        return tuple(sorted({c for _, group in self.pulses for c in group}))

    @property
    def length_ms(self) -> int:
        return max(offset for offset, _ in self.pulses)

    @property
    def pulse_count(self) -> int:
        return sum(len(group) for _, group in self.pulses)

    def check(self) -> "Stimulus":
        """Raise a ValueError that names the first problem."""
        if not self.name.strip():
            raise ValueError("A stimulus needs a name.")
        if not self.pulses or not all(group for _, group in self.pulses):
            raise ValueError(f"{self.name} has no electrodes.")
        offsets = [offset for offset, _ in self.pulses]
        if sorted(set(offsets)) != offsets:
            raise ValueError(f"The pulses of {self.name} must be in order of "
                             "time, with one entry for each time.")
        if offsets[0] != 0 or any(o % STEP_MS for o in offsets):
            raise ValueError(f"{self.name} must start at 0 and use steps of "
                             f"{STEP_MS} ms.")
        if offsets[-1] > LONGEST_MS:
            raise ValueError(f"{self.name} is longer than {LONGEST_MS} ms.")
        for _, group in self.pulses:
            if len(set(group)) != len(group):
                raise ValueError(f"{self.name} lists an electrode twice.")
            if not all(0 <= c < CHANNEL_COUNT for c in group):
                raise ValueError(
                    f"Electrodes go from 0 to {CHANNEL_COUNT - 1}."
                )
        wrong = sorted(set(self.channels) & set(NOT_STIMULABLE))
        if wrong:
            raise ValueError(f"Electrodes {wrong} are ground or reference and "
                             "cannot be stimulated.")
        if not (math.isfinite(self.current_ua)
                and 0 < self.current_ua <= MAX_CURRENT_UA):
            raise ValueError("The current must be above 0 and up to "
                             f"{MAX_CURRENT_UA:g} uA.")
        if self.pulse_us <= 0 or self.pulse_us % PULSE_STEP_US:
            raise ValueError("The pulse width must be a multiple of "
                             f"{PULSE_STEP_US} us.")
        charge = self.current_ua * self.pulse_us / 1000
        if charge > MAX_PHASE_CHARGE_NC:
            raise ValueError(f"A pulse of {self.name} carries {charge:.2f} nC."
                             f" The limit is {MAX_PHASE_CHARGE_NC:g} nC.")
        return self

    def picture(self) -> np.ndarray:
        """Time of the first pulse at every place of the 8 x 8 array, in ms."""
        found = np.full((8, 8), np.nan)
        for offset, group in reversed(self.pulses):
            for c in group:
                found[c % 8, c // 8] = offset
        return found


def together(name: str, channels: tuple[int, ...], current_ua: float
             ) -> Stimulus:
    """One pulse on all electrodes at the same moment."""
    return Stimulus(name, ((0, tuple(channels)),), current_ua)


def sequence(name: str, channels: tuple[int, ...], current_ua: float,
             gap_ms: int = 20) -> Stimulus:
    """One electrode after the other."""
    return Stimulus(name, tuple(
        (n * gap_ms, (c,)) for n, c in enumerate(channels)
    ), current_ua)


# Electrodes far apart, so that their responses hardly overlap.
SITE_A = (10, 17, 18)
SITE_B = (45, 46, 53)

PATTERN_SETS: dict[str, tuple[tuple[int, ...], ...]] = {
    "Spread electrodes": (
        (9, 29, 43, 62), (14, 25, 47, 52), (12, 33, 38, 58),
    ),
    "Partly shared electrodes": (
        (18, 27, 36, 45), (18, 28, 36, 43), (21, 27, 34, 45),
    ),
    "Separate corners": ((9, 18, 10), (14, 21, 13), (49, 42, 50)),
    "Same electrodes, other order": ((18, 27, 36, 45), (45, 36, 27, 18)),
}


def pattern_set(kind: str, current_ua: float) -> dict[str, Stimulus]:
    if kind not in PATTERN_SETS:
        raise ValueError(f"There is no pattern set called {kind!r}.")
    return {
        name: sequence(name, channels, current_ua).check()
        for name, channels in zip("ABCD", PATTERN_SETS[kind])
    }
