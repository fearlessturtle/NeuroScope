"""What every data source has in common."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import empty_spikes

READY = "ready"                # usable now
SIMULATOR = "simulator"        # usable, but only as a simulator
NOT_INSTALLED = "not installed"
NOT_CONNECTED = "not connected"


@dataclass(frozen=True)
class SourceStatus:
    """Whether a source can be used now, in words a user can act on."""

    state: str
    message: str

    @property
    def usable(self) -> bool:
        return self.state in (READY, SIMULATOR)


def is_installed(module: str) -> bool:
    """Look for a package without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@dataclass
class StreamInfo:
    """Facts about a live connection, known once it is open."""

    source: str
    origin: str
    modality: str
    sampling_rate_hz: float
    channel_ids: list[int]
    units: str = "uV"
    device: dict[str, Any] = field(default_factory=dict)
    channel_metadata: pd.DataFrame | None = None


@dataclass
class StreamChunk:
    """
    A stretch of live data.

    ``start_s`` counts from the opening of the connection, on the device's
    own clock. Spike times use the same clock. ``lost_s`` is time that the
    source knows is missing just before this chunk.
    """

    start_s: float
    duration_s: float
    signals: np.ndarray | None = None
    spikes: pd.DataFrame = field(default_factory=empty_spikes)
    waveforms: list[dict[str, Any]] = field(default_factory=list)
    lost_s: float = 0.0


class LiveSource(ABC):
    """
    A device or simulator that delivers data continuously.

    ``open``, ``chunks`` and ``close`` are always called from one background
    thread, because some devices only accept calls from the thread that
    opened them. ``chunks`` must return control at least once a second, if
    need be by yielding None, so that the user can always stop.
    """

    title: str = "Live source"

    @abstractmethod
    def open(self) -> StreamInfo:
        """Connect, or raise ConnectionError with a helpful message."""

    @abstractmethod
    def chunks(self) -> Iterator[StreamChunk | None]:
        """Yield data until the source ends."""

    @abstractmethod
    def close(self) -> None:
        """Release the connection. Must be safe to call more than once."""
