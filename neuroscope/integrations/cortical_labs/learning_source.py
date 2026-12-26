"""Puts the learning culture into the simulator of cl-sdk. Needs cl-sdk."""

from __future__ import annotations

from typing import Any

import numpy as np
from cl._sim._data_buffer import SPIKE_SAMPLES_TOTAL
from cl.sim import (
    DataSourceBatch,
    DataSourceSpike,
    SimulatorDataSource,
    SimulatorDataSourceMetadata,
)

from neuroscope.integrations.cortical_labs.response_model import RATE
from neuroscope.learning.culture import CultureSettings, LearningCulture

# The culture has no waveforms. Without this, cl-sdk looks for them in its
# short buffer, and its recorder stops when the buffer has moved on.
FLAT = np.zeros(SPIKE_SAMPLES_TOTAL, np.float32)


class LearningSource(SimulatorDataSource):
    def __init__(self, seed: int, **settings: float) -> None:
        self._seed, self._settings = seed, CultureSettings(**settings)
        self._culture: LearningCulture | None = None
        self._waiting: tuple[float, float, list[int]] | None = None

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return SimulatorDataSourceMetadata(seekable=False)

    def open(self) -> None:
        self._culture, self._waiting = (
            LearningCulture(self._settings, self._seed), None)

    def on_stim(self, stim: Any) -> None:
        current = max((abs(c) for c in stim.phase_currents_uA), default=0.0)
        time = stim.timestamp / RATE
        if self._waiting and self._waiting[:2] == (time, current):
            self._waiting[2].append(stim.channel)
            return
        self._deliver()
        self._waiting = (time, current, [stim.channel])

    def _deliver(self) -> None:
        if self._waiting:
            time, current, channels = self._waiting
            self._culture.stimulate(sorted(channels), current, time)
            self._waiting = None

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        self._deliver()
        times, channels = self._culture.advance(
            (from_timestamp + frame_count) / RATE)
        last = from_timestamp + frame_count - 1
        return DataSourceBatch(spikes=[
            DataSourceSpike(min(last, max(from_timestamp, int(t * RATE))),
                            int(c), FLAT, 0.0)
            for t, c in zip(times, channels)
        ])
