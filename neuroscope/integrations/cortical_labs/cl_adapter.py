"""
Live data from the Cortical Labs CL API.

On a CL1, the installed ``cl`` package talks to the hardware. On any other
computer the public ``cl-sdk`` package is a simulator. ``cl.is_simulator()``
tells them apart, and the result labels all data collected here.

``cl`` is imported only when a connection is made, so NeuroScope works
without it. NeuroScope never stimulates: it makes no call to ``stim()``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import MEA, RECORDED, SIMULATED, Recording
from neuroscope.integrations.base import (
    NOT_INSTALLED,
    READY,
    SIMULATOR,
    LiveSource,
    SourceStatus,
    StreamChunk,
    StreamInfo,
    is_installed,
)
from neuroscope.integrations.cortical_labs.layout import (
    UV_PER_SAMPLE_UNIT,
    channel_table,
)

SOURCE_NAME = "Cortical Labs CL API"


def _load_cl() -> ModuleType:
    # The simulator would otherwise also start its own web page.
    os.environ.setdefault("CL_SDK_VISUALISATION", "0")
    try:
        import cl
    except ImportError as error:
        raise ConnectionError(
            "The Cortical Labs SDK is not installed. Install it with "
            "'pip install cl-sdk' (Python 3.12 or newer)."
        ) from error
    return cl


def status() -> SourceStatus:
    """Report on the SDK without opening a connection."""
    if not is_installed("cl"):
        return SourceStatus(
            NOT_INSTALLED,
            "The Cortical Labs SDK is not installed. Run "
            "'pip install cl-sdk'. Files can be opened without it.",
        )
    try:
        simulator = _load_cl().is_simulator()
    except Exception as error:
        return SourceStatus(
            NOT_INSTALLED, f"The Cortical Labs SDK does not load: {error}"
        )
    if simulator:
        return SourceStatus(
            SIMULATOR,
            "No CL1 on this computer. The SDK simulator is available, and "
            "its data is not biological.",
        )
    return SourceStatus(READY, "Running on a CL1.")


class CorticalLabsStream(LiveSource):
    """Continuous spikes and signals from ``neurons.loop()``."""

    title = "Cortical Labs CL1 or simulator"

    def __init__(
        self,
        ticks_per_second: float = 10,
        include_signals: bool = True,
        include_waveforms: bool = True,
        stop_after_s: float | None = None,
    ) -> None:
        if ticks_per_second < 1:
            raise ValueError("Use at least 1 tick per second.")
        if stop_after_s is not None and stop_after_s <= 0:
            raise ValueError("The duration must be positive.")
        self.ticks_per_second = ticks_per_second
        self.include_signals = include_signals
        self.include_waveforms = include_waveforms
        self.stop_after_s = stop_after_s
        self._context: Any = None
        self._neurons: Any = None
        self._rate = 0.0

    def open(self) -> StreamInfo:
        cl = _load_cl()
        simulator = bool(cl.is_simulator())
        context = cl.open()
        self._neurons = context.__enter__()
        self._context = context
        self._rate = float(self._neurons.get_frames_per_second())
        channels = int(self._neurons.get_channel_count())
        return StreamInfo(
            source=SOURCE_NAME,
            origin=SIMULATED if simulator else RECORDED,
            modality=MEA,
            sampling_rate_hz=self._rate,
            channel_ids=list(range(channels)),
            units="uV",
            device={
                "vendor": "Cortical Labs",
                "model": "CL SDK simulator" if simulator else "CL1",
                "simulator": simulator,
            },
            channel_metadata=channel_table(channels),
        )

    def chunks(self) -> Iterator[StreamChunk]:
        # NeuroScope only watches, so a late tick is not an error here.
        loop = self._neurons.loop(
            ticks_per_second=self.ticks_per_second,
            stop_after_seconds=self.stop_after_s,
            ignore_jitter=True,
        )
        origin = expected = None
        for tick in loop:
            result = tick.analysis
            first, last = int(result.start_timestamp), int(
                result.stop_timestamp
            )
            if origin is None:
                origin = expected = first
            spikes = [
                (
                    (int(s.timestamp) - origin) / self._rate,
                    int(s.channel),
                    np.array(s.samples, dtype=np.float32)
                    if self.include_waveforms else None,
                )
                for s in result.spikes
            ]
            yield StreamChunk(
                start_s=(first - origin) / self._rate,
                duration_s=(last - first) / self._rate,
                signals=(
                    np.asarray(tick.frames, dtype=np.float32)
                    * UV_PER_SAMPLE_UNIT
                    if self.include_signals else None
                ),
                spikes=pd.DataFrame({
                    "timestamp_s": np.array([s[0] for s in spikes], float),
                    "channel": np.array([s[1] for s in spikes], int),
                }),
                waveforms=[
                    {"timestamp_s": t, "channel": c, "samples": w}
                    for t, c, w in spikes if w is not None
                ],
                lost_s=max(0, first - expected) / self._rate,
            )
            expected = last

    def close(self) -> None:
        context, self._context, self._neurons = self._context, None, None
        if context is not None:
            context.__exit__(None, None, None)


def collect_recording(
    duration_s: float = 5, include_signals: bool = True
) -> Recording:
    """Record for a fixed time. Blocks until the time has passed."""
    source = CorticalLabsStream(
        stop_after_s=duration_s, include_signals=include_signals
    )
    try:
        info = source.open()
        parts = list(source.chunks())
    finally:
        source.close()

    spikes = pd.concat([p.spikes for p in parts], ignore_index=True)
    lost = sum(p.lost_s for p in parts)
    return Recording(
        name="CL API recording",
        source=info.source,
        origin=info.origin,
        modality=info.modality,
        signals=(
            np.concatenate([p.signals for p in parts])
            if include_signals else None
        ),
        channel_ids=info.channel_ids,
        sampling_rate_hz=info.sampling_rate_hz,
        units=info.units,
        spikes=spikes.sort_values(
            ["timestamp_s", "channel"], ignore_index=True
        ),
        waveforms=[w for p in parts for w in p.waveforms],
        stated_duration_s=parts[-1].start_s + parts[-1].duration_s,
        device=info.device,
        channel_metadata=info.channel_metadata,
        source_metadata={"duration_requested_s": float(duration_s)},
        warnings=(
            [f"{lost:.2f} s of data was lost."] if lost > 0 else []
        ),
    )


def collect_cl_data(
    duration_s: float = 5,
    ticks_per_second: float = 10,
    include_waveforms: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """
    Collect spikes, waveforms and metadata, as NeuroScope 4.0 did.

    Times now count from the start of the collection.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive.")
    if ticks_per_second <= 0:
        raise ValueError("ticks_per_second must be positive.")
    source = CorticalLabsStream(
        ticks_per_second, False, include_waveforms, duration_s
    )
    try:
        info = source.open()
        parts = list(source.chunks())
    finally:
        source.close()

    spikes = pd.concat([p.spikes for p in parts], ignore_index=True)
    spikes = spikes.sort_values(
        ["timestamp_s", "channel"], ignore_index=True
    )
    waveforms = [w for p in parts for w in p.waveforms]
    return spikes, waveforms, {
        "source": "CL SDK",
        "simulator": info.device["simulator"],
        "sampling_rate_hz": int(info.sampling_rate_hz),
        "channel_count": len(info.channel_ids),
        "duration_requested_s": float(duration_s),
        "duration_s": parts[-1].start_s + parts[-1].duration_s,
        "total_spikes": len(spikes),
        "waveform_count": len(waveforms),
        "timestamp_unit": "seconds",
        "timestamp_conversion": "frames from start / sampling_rate_hz",
    }
