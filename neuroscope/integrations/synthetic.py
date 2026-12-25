"""
Synthetic signals with known properties, for testing and demonstration.

Nothing here is a model of real tissue. The shapes and rates are chosen so
that every analysis has something to find and a known answer to compare with,
which is stored in ``source_metadata["ground_truth"]``.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import (
    EEG,
    MEA,
    SYNTHETIC,
    Recording,
    empty_spikes,
)
from neuroscope.integrations.base import LiveSource, StreamChunk, StreamInfo
from neuroscope.integrations.cortical_labs.layout import channel_table

SOURCE_NAME = "NeuroScope synthetic generator"


def simulate_spike_events(
    channels: int = 32,
    duration_s: float = 30,
    rate_hz: float = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Random spikes with occasional single-channel bursts (from v3)."""
    if channels < 1 or duration_s <= 0 or rate_hz < 0:
        raise ValueError("Invalid settings for synthetic spikes.")
    random = np.random.default_rng(seed)
    times, ids = [], []
    for channel in range(channels):
        count = random.poisson(rate_hz * random.uniform(0.5, 1.5) * duration_s)
        train = random.uniform(0, duration_s, count)
        if random.random() < 0.65:
            centre = random.uniform(1, max(1.1, duration_s - 1))
            train = np.append(
                train,
                centre + random.uniform(0, 0.08, random.integers(3, 9)),
            )
        train = train[train <= duration_s]
        times.append(train)
        ids.append(np.full(len(train), channel))
    return pd.DataFrame({
        "timestamp_s": np.concatenate(times),
        "channel": np.concatenate(ids).astype(int),
    }).sort_values("timestamp_s", ignore_index=True)


def spike_shape(sampling_rate_hz: float) -> np.ndarray:
    """A negative peak and a smaller, slower positive one. Peak is -1."""
    t = np.arange(-0.001, 0.002, 1 / sampling_rate_hz)
    shape = (
        -np.exp(-((t / 0.00015) ** 2))
        + 0.35 * np.exp(-(((t - 0.0006) / 0.0003) ** 2))
    )
    return shape / np.abs(shape).max()


def synthetic_mea(
    duration_s: float = 10.0,
    channels: int = 64,
    sampling_rate_hz: float = 25_000,
    rate_hz: float = 2.0,
    burst_interval_s: float | None = 3.0,
    noise_uv: float = 5.0,
    spike_uv: float = 60.0,
    mains_uv: float = 0.0,
    artifacts: int = 0,
    include_signals: bool = True,
    seed: int = 0,
    stimulus_interval_s: float | None = None,
) -> Recording:
    """
    A micro-electrode array recording with network bursts.

    Two groups of channels (the lower and upper half) take turns bursting,
    so activity is strongly related inside a group and hardly between them.
    With ``stimulus_interval_s``, events are added and every fourth channel
    answers them 15 to 40 ms later.
    """
    if duration_s <= 0 or channels < 2 or sampling_rate_hz < 5_000:
        raise ValueError(
            "Use a positive duration, at least 2 channels and 5,000 Hz."
        )
    random = np.random.default_rng(seed)
    count = int(round(duration_s * sampling_rate_hz))
    shape = spike_shape(sampling_rate_hz)
    half = channels // 2
    margin = 0.005

    bursts = []
    if burst_interval_s:
        starts = np.arange(burst_interval_s / 2, duration_s - 0.3,
                           burst_interval_s)
        bursts = [
            {"start_s": float(s), "group": n % 2}
            for n, s in enumerate(starts)
        ]

    stimuli = np.empty(0)
    if stimulus_interval_s:
        stimuli = np.arange(
            stimulus_interval_s / 2, duration_s - 0.1, stimulus_interval_s
        )

    rows = []
    for channel in range(channels):
        activity = rate_hz * random.uniform(0.5, 1.5)
        train = [random.uniform(
            margin, duration_s - margin,
            random.poisson(activity * duration_s),
        )]
        for burst in bursts:
            if burst["group"] == int(channel >= half):
                train.append(
                    burst["start_s"] + random.uniform(0, 0.15, 8)
                )
        if channel % 4 == 0:
            for stimulus in stimuli:
                train.append(stimulus + random.uniform(0.015, 0.04, 2))
        times = np.sort(np.concatenate(train))
        # A neuron cannot fire twice within its refractory period.
        kept: list[float] = []
        for t in times:
            if not kept or t - kept[-1] >= 0.003:
                kept.append(float(t))
        rows += [(t, channel) for t in kept]

    spikes = pd.DataFrame(
        rows, columns=["timestamp_s", "channel"]
    ).astype({"timestamp_s": float, "channel": int})
    spikes["timestamp_s"] = (
        np.round(spikes["timestamp_s"] * sampling_rate_hz)
        / sampling_rate_hz
    )
    spikes = spikes.sort_values(["timestamp_s", "channel"], ignore_index=True)

    signals, waveforms, glitches = None, [], []
    if include_signals:
        signals = random.normal(
            0, noise_uv, (count, channels)
        ).astype(np.float32)
        if mains_uv:
            mains = mains_uv * np.sin(
                2 * np.pi * 50 * np.arange(count) / sampling_rate_hz
            )
            signals += mains[:, None].astype(np.float32)
        before = int(np.argmax(-shape))
        sizes = spike_uv * random.uniform(0.8, 1.2, channels)
        for t, channel in spikes.itertuples(index=False):
            first = int(round(t * sampling_rate_hz)) - before
            low, high = max(first, 0), min(first + len(shape), count)
            signals[low:high, channel] += (
                sizes[channel] * shape[low - first:high - first]
            ).astype(np.float32)
        for t, channel in spikes.itertuples(index=False):
            first = int(round(t * sampling_rate_hz)) - before
            if first >= 0 and first + len(shape) <= count:
                waveforms.append({
                    "timestamp_s": t, "channel": int(channel),
                    "samples": signals[
                        first:first + len(shape), channel
                    ].copy(),
                })
        for _ in range(artifacts):
            channel = int(random.integers(channels))
            first = int(random.integers(count // 20, count - count // 20))
            length = int(0.02 * sampling_rate_hz)
            signals[first:first + length, channel] += 15 * spike_uv
            glitches.append({
                "channel": channel, "start_s": first / sampling_rate_hz
            })

    table = channel_table(channels)
    table["role"] = "recording"    # every synthetic channel carries signal
    return Recording(
        name="Synthetic MEA recording",
        source=SOURCE_NAME,
        origin=SYNTHETIC,
        modality=MEA,
        signals=signals,
        channel_ids=list(range(channels)),
        sampling_rate_hz=float(sampling_rate_hz),
        units="uV",
        spikes=spikes,
        waveforms=waveforms,
        events=pd.DataFrame({
            "timestamp_s": stimuli, "event": "synthetic stimulus",
        }) if len(stimuli) else None,
        stated_duration_s=float(duration_s),
        device={"vendor": "NeuroScope", "model": "Synthetic generator"},
        channel_metadata=table,
        source_metadata={
            "seed": seed,
            "ground_truth": {
                "network_bursts": bursts,
                "noise_uv": noise_uv,
                "spike_uv": spike_uv,
                "artifacts": glitches,
                "responding_channels": (
                    list(range(0, channels, 4)) if len(stimuli) else []
                ),
                "groups": [list(range(half)), list(range(half, channels))],
            },
        },
    )


def synthetic_eeg(
    duration_s: float = 30.0,
    channels: int = 8,
    sampling_rate_hz: float = 250,
    rhythm_hz: float = 10.0,
    coupled: int = 4,
    lag_ms: float = 0.0,
    noise_uv: float = 5.0,
    rhythm_uv: float = 15.0,
    seed: int = 0,
) -> Recording:
    """
    Slow signals with a rhythm that the first ``coupled`` channels share.

    Every later channel has its own rhythm of the same frequency, with a
    phase that drifts independently. ``lag_ms`` delays each coupled channel
    after the one before it.
    """
    if duration_s <= 0 or not 0 <= coupled <= channels or channels < 1:
        raise ValueError("Invalid settings for synthetic slow signals.")
    if not 0 < rhythm_hz < sampling_rate_hz / 2:
        raise ValueError("The rhythm must be below half the sampling rate.")
    random = np.random.default_rng(seed)
    count = int(round(duration_s * sampling_rate_hz))
    pad = int(np.ceil(channels * lag_ms / 1000 * sampling_rate_hz))
    time_s = np.arange(count + pad) / sampling_rate_hz

    def rhythm() -> np.ndarray:
        drift = np.cumsum(
            random.normal(0, 1.5 / np.sqrt(sampling_rate_hz), len(time_s))
        )
        return np.sin(2 * np.pi * rhythm_hz * time_s + drift)

    shared = rhythm()
    signals = np.empty((count, channels))
    for channel in range(channels):
        if channel < coupled:
            shift = int(round(channel * lag_ms / 1000 * sampling_rate_hz))
            wave = shared[pad - shift:pad - shift + count]
        else:
            wave = rhythm()[:count]
        signals[:, channel] = rhythm_uv * wave
    signals += random.normal(0, noise_uv, signals.shape)

    return Recording(
        name="Synthetic slow signals",
        source=SOURCE_NAME,
        origin=SYNTHETIC,
        modality=EEG,
        signals=signals.astype(np.float32),
        channel_ids=list(range(channels)),
        sampling_rate_hz=float(sampling_rate_hz),
        units="uV",
        device={"vendor": "NeuroScope", "model": "Synthetic generator"},
        source_metadata={
            "seed": seed,
            "ground_truth": {
                "rhythm_hz": rhythm_hz,
                "coupled_channels": list(range(coupled)),
                "lag_ms": lag_ms,
            },
        },
    )


class SyntheticStream(LiveSource):
    """Plays an endless synthetic MEA recording at real-time speed."""

    title = "Synthetic live signal"

    def __init__(
        self,
        chunk_s: float = 0.1,
        realtime: bool = True,
        stop_after_s: float | None = None,
        **settings: Any,
    ) -> None:
        self.chunk_s = chunk_s
        self.realtime = realtime
        self.stop_after_s = stop_after_s
        self.settings = {"duration_s": 12.0, **settings}
        self._block: Recording | None = None

    def open(self) -> StreamInfo:
        block = self._block = synthetic_mea(**self.settings)
        return StreamInfo(
            source=block.source,
            origin=block.origin,
            modality=block.modality,
            sampling_rate_hz=block.sampling_rate_hz,
            channel_ids=block.channel_ids,
            units=block.units,
            device=block.device,
            channel_metadata=block.channel_metadata,
        )

    def chunks(self) -> Iterator[StreamChunk]:
        block = self._block
        assert block is not None
        rate = block.sampling_rate_hz
        size = int(round(self.chunk_s * rate))
        spike_times = block.spikes["timestamp_s"].to_numpy()
        wave_times = np.array([w["timestamp_s"] for w in block.waveforms])
        began = time.monotonic()
        sent = passed = 0
        while True:
            for first in range(0, len(block.signals) - size + 1, size):
                if self.stop_after_s and sent / rate >= self.stop_after_s:
                    return
                low, high = first / rate, (first + size) / rate
                shift = passed / rate
                rows = block.spikes[
                    (spike_times >= low) & (spike_times < high)
                ]
                waves = np.flatnonzero(
                    (wave_times >= low) & (wave_times < high)
                )
                yield StreamChunk(
                    start_s=sent / rate,
                    duration_s=size / rate,
                    signals=block.signals[first:first + size],
                    spikes=(
                        rows.assign(timestamp_s=rows["timestamp_s"] + shift)
                        if len(rows) else empty_spikes()
                    ),
                    waveforms=[
                        {
                            **block.waveforms[i],
                            "timestamp_s":
                                block.waveforms[i]["timestamp_s"] + shift,
                        }
                        for i in waves
                    ],
                )
                sent += size
                if self.realtime:
                    ahead = sent / rate - (time.monotonic() - began)
                    if ahead > 0:
                        time.sleep(ahead)
            passed = sent

    def close(self) -> None:
        self._block = None
