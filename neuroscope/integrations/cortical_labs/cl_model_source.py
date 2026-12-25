"""Puts the response model into the simulator of cl-sdk. Needs cl-sdk."""

from __future__ import annotations

from cl.sim import (
    DataSourceBatch,
    DataSourceSpike,
    SimulatorDataSource,
    SimulatorDataSourceMetadata,
)

from neuroscope.core.experiment import ModelSettings
from neuroscope.integrations.cortical_labs.response_model import ResponseModel


class ResponseSource(SimulatorDataSource):
    def __init__(self, seed: int, **settings: float) -> None:
        self._seed, self._settings = seed, ModelSettings(**settings)
        self._model: ResponseModel | None = None

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return SimulatorDataSourceMetadata(seekable=False)

    def open(self) -> None:
        self._model = ResponseModel(self._settings, self._seed)

    def on_stim(self, stim) -> None:
        current = max((abs(c) for c in stim.phase_currents_uA), default=0.0)
        self._model.stimulate(stim.channel, current, stim.timestamp)

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        found = self._model.advance(from_timestamp + frame_count)
        return DataSourceBatch(spikes=[
            DataSourceSpike(max(frame, from_timestamp), channel)
            for frame, channel in found
        ])
