"""
A small made-up network that answers stimulation.

The simulator of cl-sdk makes random spikes that do not react to pulses,
so a closed loop has nothing to change there. It runs inside that
simulator, through the documented ``cl.sim`` data sources, or alone.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from neuroscope.core.experiment import ModelSettings
from neuroscope.integrations.cortical_labs.layout import (
    CHANNEL_COUNT,
    NOT_STIMULABLE,
)

RATE = 25_000
REFRACTORY = int(0.003 * RATE)
FIRST_ANSWER = int(0.003 * RATE)
NEIGHBOUR_CHANCE = 0.04
HALF_CURRENT_UA = 0.5    # current for half the response


class ResponseModel:
    """Spikes in order of time, in frames of 1/25,000 s."""

    def __init__(self, settings: ModelSettings, seed: int) -> None:
        self.settings = settings
        self.channels = [
            c for c in range(CHANNEL_COUNT) if c not in NOT_STIMULABLE
        ]
        # separate random streams
        self._own = np.random.default_rng([seed, 0])
        self._answers = np.random.default_rng([seed, 1])
        place = np.array([(c % 8, c // 8) for c in range(CHANNEL_COUNT)])
        self._distance = np.hypot(*(place[:, None] - place[None]).T)
        self._queue: list[tuple[int, int, bool]] = []
        self._last = np.full(CHANNEL_COUNT, -REFRACTORY)
        self.now = 0
        for channel in self.channels:
            self._spontaneous(channel, 0)

    def _spontaneous(self, channel: int, after: int) -> None:
        wait = self._own.exponential(RATE / self.settings.rate_hz)
        heapq.heappush(self._queue, (after + 1 + int(wait), channel, True))

    def _answer(self, channel: int, frame: int, distance: float) -> None:
        delay = FIRST_ANSWER + int(
            RATE * (0.001 * distance + self._answers.exponential(0.003))
        )
        # may already be in the past
        heapq.heappush(
            self._queue, (max(frame + delay, self.now), channel, False)
        )

    def stimulate(self, channel: int, current_ua: float, frame: int) -> None:
        strength = self.settings.response * abs(current_ua) / (
            abs(current_ua) + HALF_CURRENT_UA
        )
        if strength <= 0:
            return    # ignores pulses
        for other in self.channels:
            distance = float(self._distance[channel, other])
            chance = strength * math.exp(-distance / self.settings.spread)
            if self._answers.random() < chance:
                self._answer(other, frame, distance)

    def advance(self, until: int) -> list[tuple[int, int]]:
        """All spikes from the present moment up to ``until``."""
        spikes = []
        while self._queue and self._queue[0][0] < until:
            frame, channel, own = heapq.heappop(self._queue)
            if own:
                self._spontaneous(channel, frame)
            if frame - self._last[channel] < REFRACTORY:
                continue
            self._last[channel] = frame
            spikes.append((frame, channel))
            for other in self.channels:
                if 0 < self._distance[channel, other] < 1.5:
                    if self._answers.random() < NEIGHBOUR_CHANCE:
                        self._answer(other, frame, 1.0)
        self.now = until
        return spikes
