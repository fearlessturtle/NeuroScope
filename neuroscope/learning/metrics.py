"""
Learning-related measures. Each one has a written definition.

Everything that NeuroScope already calculates comes from ``core``. What is
added here are measures of responses and of change. The ones marked ``own``
are working definitions of this program, not established measures of learning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroscope.core import frequency, network_analysis, quality
from neuroscope.core.recording import EEG, Recording
from neuroscope.core.spike_analysis import calculate_isi, detect_spikes
from neuroscope.integrations.synthetic import spike_shape
from neuroscope.learning.protocol import Protocol
from neuroscope.learning.stimuli import USABLE


@dataclass(frozen=True)
class Definition:
    text: str
    own: bool = False      # a working definition of this program


DEFINITIONS: dict[str, Definition] = {
    "Mean firing rate": Definition(
        "Spikes divided by time and by the number of electrodes that can "
        "record, silent ones included. Spikes that pulses evoke count too."),
    "Spike count": Definition(
        "Spikes on all electrodes from a stimulus until 60 ms after its last "
        "pulse, without the 3 ms after each pulse."),
    "Evoked spikes": Definition(
        "Spike count minus the number expected in the same time from the rate "
        "in the second before the stimulus. This is the response strength in "
        "all six experiments, and the response amplitude when only spike "
        "times exist.", own=True),
    "Response amplitude": Definition(
        "Evoked spikes when only spike times exist. In a voltage signal, the "
        "peak of the detected spikes in microvolts, which describes the "
        "signal and not the strength of a response."),
    "Response latency": Definition(
        "Time from the first pulse to the first spike of each answering "
        "electrode, then the median over electrodes. Spontaneous spikes "
        "count too, so it is an upper limit for weak responses."),
    "Answering electrodes": Definition(
        "Electrodes with at least one spike in the response window."),
    "Inter-spike interval": Definition(
        "Time between two spikes of one electrode, and the median over all."),
    "Burst frequency": Definition(
        "Network bursts per minute: at least 10 spikes within 100 ms on at "
        "least 5 electrodes. The limits are fixed, so that phases can be "
        "compared. Strong responses to a stimulus can count as bursts."),
    "RMS": Definition(
        "Root mean square of the voltage around its median. Rises with "
        "spikes and with noise."),
    "SNR": Definition(
        "RMS over the fast noise in decibels, and the median spike height "
        "over the noise of the spike band."),
    "Signal quality": Definition(
        "Good, Check or Poor, with the reason, as in Signal Analysis. The "
        "limits are starting points and not validated."),
    "Channel correlation": Definition(
        "Pearson correlation of the spike counts of two electrodes in bins "
        "of 100 ms."),
    "Network synchronization index": Definition(
        "Mean channel correlation over all pairs of active electrodes. It "
        "also rises with the firing rate and with the size of bursts.",
        own=True),
    "Spectral power": Definition(
        "Power spectral density by Welch's method. For spike times it is the "
        "spectrum of the population rate in bins of 10 ms, in spikes squared "
        "per second squared and hertz."),
    "Band power": Definition(
        "Spectral power summed from delta to gamma. In a culture these names "
        "only label a frequency range, not a brain state."),
    "Response similarity": Definition(
        "Cosine between the mean responses to two stimuli, over electrodes: "
        "1 for the same pattern whatever its strength, 0 for no electrode in "
        "common. It rises with spontaneous activity."),
    "Classification accuracy": Definition(
        "Share of responses that a nearest-mean classifier gives to the "
        "right stimulus, on trials it was not trained with. It measures the "
        "information in the spikes, not whether the culture uses it."),
    "Trial-to-trial variability": Definition(
        "Fano factor: variance of the spike count over trials divided by its "
        "mean. 1 for random spikes, more when the response itself changes."),
    "Change beyond the control": Definition(
        "Change of the treated cultures minus the change of the control "
        "cultures over the same time.", own=True),
    "Performance improvement": Definition(
        "Score in the last fifth of the last session minus the score in the "
        "first fifth of the first one, in percentage points.", own=True),
    "Response retention": Definition(
        "Change beyond the control after the rest, divided by the same "
        "change right after the training. 100% means that all of it stayed. "
        "Not given when there was no clear change to keep.", own=True),
}

SYNC_BIN_S = 0.1
BURST = {"window_ms": 100.0, "min_spikes": 10, "min_channels": 5}


def usable_part(recording: Recording) -> Recording:
    """Without ground and reference electrodes."""
    keep = [c for c in recording.channel_ids if c in set(USABLE)]
    return recording.select(keep)


def phase_table(recording: Recording, protocol: Protocol,
                names: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Rate, intervals, bursts and synchronization in every phase."""
    data = usable_part(recording).spikes[["timestamp_s", "channel"]]
    times = data["timestamp_s"].to_numpy(float)
    rows = []
    for phase in protocol.phases:
        if names is not None and phase.name not in names:
            continue
        part = data[(times >= phase.start_s) & (times < phase.end_s)]
        length = phase.length_s
        bursts = network_analysis.detect_network_bursts(part, **BURST)
        gaps = calculate_isi(part)["isi_ms"] if len(part) else pd.Series(
            dtype=float)
        rows.append({
            "phase": phase.name, "seconds": length, "spikes": len(part),
            "rate_hz": len(part) / length / len(USABLE),
            "active_electrodes": int(part["channel"].nunique()),
            "median_isi_ms": float(gaps.median()) if len(gaps) else np.nan,
            "bursts_per_minute": 60 * len(bursts) / length,
            "synchronization_index":
                network_analysis.network_synchronization_index(
                    part, SYNC_BIN_S, phase.start_s, length
                )["synchronization_index"],
        })
    return pd.DataFrame(rows)


def variability(counts: np.ndarray) -> float:
    """Fano factor of spike counts over trials."""
    x = np.asarray(counts, float)
    if len(x) < 2 or x.mean() <= 0:
        return float("nan")
    return float(x.var(ddof=1) / x.mean())


def similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Cosine between two mean responses."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / size) if np.isfinite(size) and size > 0 else (
        float("nan"))


def population_spectrum(
    recording: Recording, start_s: float, length_s: float,
    bin_s: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Spectrum of the population rate, and its power from delta to gamma."""
    times = usable_part(recording).spikes["timestamp_s"].to_numpy(float)
    count = int(round(length_s / bin_s))
    rate = np.histogram(
        times, start_s + np.arange(count + 1) * bin_s
    )[0] / bin_s
    found = frequency.frequency_summary(
        rate[:, None], 1 / bin_s, [0], frequency.BANDS
    )
    return found["frequencies_hz"], found["psd"][:, 0], found["bands"][
        ["band", "power", "relative_power"]
    ]


def with_voltage(
    recording: Recording, start_s: float, seconds: float = 5.0,
    electrodes: int = 8, noise_uv: float = 5.0, spike_uv: float = 60.0,
) -> Recording:
    """
    Draw a voltage signal for simulated spikes: noise plus spike shapes.

    The simulated culture has no voltage of its own. This one lets the signal
    measures be tried, and says nothing that the spikes do not.
    """
    if recording.is_real:
        raise ValueError("A recording of a device is never given a made-up "
                         "signal.")
    rate = 25_000.0
    counts = usable_part(recording).spikes["channel"].value_counts()
    channels = sorted(int(c) for c in counts.index[:electrodes])
    if not channels:
        raise ValueError("There are no spikes to draw.")
    part = recording.select(channels, start_s, start_s + seconds)
    size = int(seconds * rate)
    random = np.random.default_rng(int(start_s * 1000) + 7)
    signals = random.normal(0, noise_uv, (size, len(channels))).astype(
        np.float32)
    shape = spike_shape(rate)
    before = int(np.argmax(-shape))
    for time, channel in part.spikes[["timestamp_s", "channel"]].itertuples(
        index=False
    ):
        first = int(round((time - start_s) * rate)) - before
        low, high = max(first, 0), min(first + len(shape), size)
        if high > low:
            signals[low:high, channels.index(channel)] += (
                spike_uv * shape[low - first:high - first]
            ).astype(np.float32)
    part.signals, part.sampling_rate_hz = signals, rate
    part.signal_start_s, part.units = start_s, "uV"
    part.history.append("voltage drawn from the simulated spikes")
    return part


def signal_metrics(
    recording: Recording, mains_hz: float = 50.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Amplitude, noise, quality and band power of every electrode."""
    if not recording.has_signals:
        raise ValueError(
            "This session holds spike times without a voltage signal, so RMS, "
            "SNR and signal quality cannot be calculated."
        )
    spikes = None
    if recording.can_resolve_spikes:
        spikes, _ = detect_spikes(
            recording.signals, recording.sampling_rate_hz,
            recording.channel_ids,
        )
    table = quality.quality_table(
        recording.signals, recording.sampling_rate_hz, recording.channel_ids,
        mains_hz, keep_spikes=recording.modality != EEG, spikes=spikes,
    )
    if spikes is not None:
        table["spike_amplitude_uv"] = table["channel"].map(
            spikes["amplitude"].abs().groupby(spikes["channel"]).median()
        )
    bands = frequency.frequency_summary(
        recording.signals, recording.sampling_rate_hz, recording.channel_ids,
        frequency.bands_for(recording.modality),
    )["bands"]
    return table, bands
