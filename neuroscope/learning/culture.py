"""
A simulated culture that can change.

The simulator of cl-sdk ignores pulses, and the response model of the
Experiment Builder answers them but never changes. This network has three
ways of changing, and **all three are written into it**:

1. **Pairing.** When electrode B gets a pulse within 100 ms after electrode A,
   the path from A grows towards the electrodes that B drives, more so
   when B comes soon and when both pulses are strong. A then answers partly
   like B. Weak test pulses change little.
2. **Tiring.** Every pulse leaves its own path weaker. It recovers with time.
3. **Coupling.** Pulses make more electrodes take part in the network bursts
   that arise by themselves.

What pairing and coupling add is partly kept and partly forgotten. Each way
can be switched off. A culture with all of them off is the test of an
analysis: it must find nothing there.

The numbers are invented and were fitted to no measurement. A result shows
that a protocol and its analysis can find such a change, not that living
cells change in this way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from neuroscope.integrations.cortical_labs.layout import (
    CHANNEL_COUNT,
    NOT_STIMULABLE,
)

FIRST_ANSWER_S = 0.003
REFRACTORY_S = 0.003
HALF_CURRENT_UA = 0.5     # current at which half of the full answer is reached
PAIR_FROM_S, PAIR_TO_S = 0.005, 0.1
PAIR_FADE_S = 0.04
BLOCK_S = 1.0
JOIN, JOIN_MORE = 0.35, 0.55    # chance to take part in a network burst


@dataclass(frozen=True)
class CultureSettings:
    """Invented values. Zero switches a way of changing off."""

    rate_hz: float = 1.0          # spontaneous spikes per second and electrode
    answer: float = 0.8           # spikes next to an electrode, strong pulse
    reach: float = 1.0            # reach of a pulse, in electrode distances
    bursts_per_minute: float = 6.0
    pairing: float = 0.06         # share of the way per strong pair
    tiring: float = 0.08          # share lost per pulse
    recovery_s: float = 30.0
    coupling: float = 0.01        # share of the way per pulse
    lasting: float = 0.5          # share of a change that is not forgotten
    forget_s: float = 300.0       # time in which the rest falls to 37%

    def check(self) -> "CultureSettings":
        limits = {
            "rate_hz": (0.05, 20), "answer": (0, 3), "reach": (0.2, 4),
            "bursts_per_minute": (0, 60), "pairing": (0, 1), "tiring": (0, 1),
            "recovery_s": (0.1, 3600), "coupling": (0, 1), "lasting": (0, 1),
            "forget_s": (1, 1e6),
        }
        for name, (low, high) in limits.items():
            value = getattr(self, name)
            if not (math.isfinite(value) and low <= value <= high):
                raise ValueError(
                    f"The setting {name} must be between {low:g} and {high:g}."
                )
        return self

    def unchanging(self) -> "CultureSettings":
        """The same culture, but nothing in it can change."""
        return replace(self, pairing=0.0, tiring=0.0, coupling=0.0)


class LearningCulture:
    """
    Spikes in order of time, in seconds.

    Pulses and time must move forward. Spontaneous spikes come from their own
    random numbers, so two cultures with the same seed fire alike until their
    treatment differs.
    """

    def __init__(self, settings: CultureSettings, seed: int) -> None:
        self.settings = settings.check()
        traits = np.random.default_rng([seed, 0])
        self._own = np.random.default_rng([seed, 1])
        self._answers = np.random.default_rng([seed, 2])
        self.usable = np.array([
            c not in NOT_STIMULABLE for c in range(CHANNEL_COUNT)
        ])
        place = np.array([(c % 8, c // 8) for c in range(CHANNEL_COUNT)])
        self.distance = np.hypot(*(place[:, None] - place[None]).T)
        self.direct = (
            np.exp(-self.distance / settings.reach) * self.usable
            * traits.lognormal(-0.125, 0.5, self.distance.shape)
        )
        self.rates = (
            settings.rate_hz * traits.uniform(0.5, 1.5, CHANNEL_COUNT)
            * self.usable
        )
        self.talent = float(traits.lognormal(-0.045, 0.3))
        self.short = np.zeros_like(self.direct)    # paired paths, forgotten
        self.long = np.zeros_like(self.direct)     # paired paths, kept
        self.join_short = self.join_long = 0.0
        self.fresh = np.ones(CHANNEL_COUNT)
        self.last_pulse = np.full(CHANNEL_COUNT, -np.inf)
        self.last_strength = np.zeros(CHANNEL_COUNT)
        self._last_spike = np.full(CHANNEL_COUNT, -np.inf)
        self._times: list[np.ndarray] = []
        self._channels: list[np.ndarray] = []
        self._ready = 0.0          # spontaneous spikes exist up to here
        self._changed = 0.0        # time of the last forgetting
        self.now = 0.0

    def paths(self) -> np.ndarray:
        """Expected spikes, electrode to electrode, of a rested culture."""
        return self.settings.answer * (self.direct + self.short + self.long)

    def _forget(self, time: float) -> None:
        fade = math.exp(-max(0.0, time - self._changed)
                        / self.settings.forget_s)
        self.short *= fade
        self.join_short *= fade
        self._changed = max(time, self._changed)

    def stimulate(self, channels: tuple[int, ...] | list[int],
                  current_ua: float, time: float) -> None:
        s = self.settings
        self._grow_to(time)
        self._forget(time)
        strength = abs(current_ua) / (abs(current_ua) + HALF_CURRENT_UA)
        for c in channels:
            pause = time - self.last_pulse[c]
            if pause > 0:
                self.fresh[c] = 1 - (1 - self.fresh[c]) * math.exp(
                    -pause / s.recovery_s
                )
            expected = s.answer * strength * self.fresh[c] * (
                self.direct[c] + self.short[c] + self.long[c]
            )
            spikes = self._answers.poisson(expected)
            targets = np.repeat(np.arange(CHANNEL_COUNT), spikes)
            wait = self._answers.exponential(0.005, len(targets))
            self._times.append(
                time + FIRST_ANSWER_S + 0.001 * self.distance[c, targets]
                + wait
            )
            self._channels.append(targets)
            self.fresh[c] *= 1 - s.tiring
            self._pair(c, time, strength)
            self.last_pulse[c] = time
            self.last_strength[c] = strength
        step = s.coupling * self.talent
        change = min(1.0, step) * (1 - self.join_short - self.join_long)
        self.join_long += s.lasting * change
        self.join_short += (1 - s.lasting) * change

    def _pair(self, later: int, time: float, strength: float) -> None:
        """Earlier electrodes learn to drive what this one drives."""
        s = self.settings
        if s.pairing <= 0:
            return
        pause = time - self.last_pulse
        first = np.flatnonzero((pause >= PAIR_FROM_S) & (pause <= PAIR_TO_S))
        first = first[first != later]
        if len(first) == 0:
            return
        size = np.minimum(1.0, (
            s.pairing * self.talent * strength * self.last_strength[first]
            * np.exp(-(pause[first] - PAIR_FROM_S) / PAIR_FADE_S)
        ))
        # Only what is still missing is added, so the path cannot grow beyond
        # the one it copies.
        now = self.short[first] + self.long[first]
        change = size[:, None] * np.maximum(0.0, self.direct[later] - now)
        self.long[first] += s.lasting * change
        self.short[first] += (1 - s.lasting) * change

    def _grow_to(self, time: float) -> None:
        """Make the spontaneous spikes of every second that has begun."""
        s, random = self.settings, self._own
        while self._ready <= time:
            start = self._ready
            counts = random.poisson(self.rates * BLOCK_S)
            self._channels.append(np.repeat(np.arange(CHANNEL_COUNT), counts))
            self._times.append(
                start + random.uniform(0, BLOCK_S, int(counts.sum()))
            )
            for _ in range(random.poisson(s.bursts_per_minute / 60 * BLOCK_S)):
                begin = start + random.uniform(0, BLOCK_S)
                # As many random numbers whatever the coupling is, so that a
                # treated culture and its twin have the same bursts.
                joins = random.random(CHANNEL_COUNT)
                many = 1 + random.poisson(1.5, CHANNEL_COUNT)
                wait = random.exponential(0.04, (CHANNEL_COUNT, 12))
                chance = JOIN + JOIN_MORE * (self.join_short + self.join_long)
                for c in np.flatnonzero((joins < chance) & self.usable):
                    count = min(many[c], 12)
                    self._times.append(begin + wait[c, :count])
                    self._channels.append(np.full(count, c))
            self._ready += BLOCK_S

    def advance(self, until: float) -> tuple[np.ndarray, np.ndarray]:
        """Times and electrodes of all spikes up to ``until``."""
        self._grow_to(until)
        self._forget(until)
        times = np.concatenate(self._times or [np.empty(0)])
        channels = np.concatenate(
            self._channels or [np.empty(0, int)]
        ).astype(int)
        later = times >= until
        self._times, self._channels = [times[later]], [channels[later]]
        times, channels = times[~later], channels[~later]
        # A spike may have been due before the last call. It comes now.
        times = np.maximum(times, self.now)
        order = np.lexsort((times, channels))
        times, channels = times[order], channels[order]
        if len(times):
            before = np.where(
                np.concatenate([[True], np.diff(channels) != 0]),
                self._last_spike[channels],
                np.concatenate([[-np.inf], times[:-1]]),
            )
            keep = times - before >= REFRACTORY_S
            times, channels = times[keep], channels[keep]
            np.maximum.at(self._last_spike, channels, times)
        self.now = until
        order = np.argsort(times, kind="stable")
        return times[order], channels[order]
