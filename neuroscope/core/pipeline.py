"""
The standard analysis of a recording, used by the reports, the exports and
the command line. It skips what does not suit a recording and says why.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core import connectivity as links
from neuroscope.core.frequency import bands_for, frequency_summary
from neuroscope.core.network_analysis import (
    channel_activity_matrix,
    detect_network_bursts,
    network_burst_summary,
)
from neuroscope.core.propagation import burst_participation
from neuroscope.core.quality import quality_table
from neuroscope.core.recording import EEG, MEA, Recording
from neuroscope.core.signal_processing import downsample
from neuroscope.core.spike_analysis import (
    burst_statistics,
    calculate_isi,
    detect_bursts,
    detect_bursts_max_interval,
    detect_spikes,
    firing_rate_statistics,
    local_variation,
)

SPIKE_MEASURES = ("STTC", "Pearson", "Spearman")
SIGNAL_MEASURES = ("wPLI", "Coherence", "PLV", "Pearson")
# About 250 MB of 64-bit samples.
MAX_VALUES = 32_000_000


@dataclass
class AnalysisSettings:
    """Everything that changes a result. Saved with every export."""

    mains_hz: float = 50.0
    resolution_hz: float = 0.5
    bands: dict[str, tuple[float, float]] | None = None
    max_signal_s: float = 60.0
    spike_threshold_sd: float = 5.0
    spike_polarity: str = "negative"
    bin_width_s: float = 0.1
    burst_method: str = "MaxInterval"
    burst_isi_ms: float = 100.0
    burst_min_spikes: int = 3
    network_burst_window_ms: float | None = None
    network_burst_min_spikes: int = 10
    network_burst_min_channels: int = 5
    spike_measure: str = "STTC"
    sttc_window_ms: float = 50.0
    signal_measure: str = "wPLI"
    signal_band_hz: tuple[float, float] = (8.0, 12.0)
    edge_threshold: float = 0.3

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def bands_of(self, modality: str) -> dict[str, tuple[float, float]]:
        return dict(self.bands) if self.bands else bands_for(modality)


@dataclass
class AnalysisResult:
    recording: Recording
    settings: AnalysisSettings
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    values: dict[str, float | str] = field(default_factory=dict)
    spectrum: tuple[np.ndarray, np.ndarray] | None = None
    channels: list[int] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


def working_channels(recording: Recording) -> list[int]:
    """Channels that record. Ground and reference electrodes do not."""
    table = recording.channel_metadata
    if table is None or "role" not in table.columns:
        return list(recording.channel_ids)
    other = set(table.loc[table["role"] != "recording", "channel"])
    return [c for c in recording.channel_ids if c not in other]


def signal_part(recording: Recording, max_s: float) -> Recording:
    """The first part of the signal that fits the time and memory limits."""
    if not recording.has_signals:
        raise ValueError("This recording has no signal.")
    rate = recording.sampling_rate_hz
    limit = min(max_s, MAX_VALUES / rate / recording.channel_count)
    if len(recording.signals) / rate <= limit:
        return recording
    start = recording.times()[0]
    return recording.select(start_s=start, end_s=start + limit)


def channel_bursts(
    spikes: pd.DataFrame, settings: AnalysisSettings
) -> pd.DataFrame:
    if settings.burst_method == "MaxInterval":
        return detect_bursts_max_interval(
            spikes, min_spikes=settings.burst_min_spikes
        )
    return detect_bursts(
        spikes, settings.burst_isi_ms, settings.burst_min_spikes
    )


def network_bursts(
    spikes: pd.DataFrame, settings: AnalysisSettings
) -> pd.DataFrame:
    active = spikes["channel"].nunique()
    if active < 2:
        raise ValueError("Network bursts need at least 2 active channels.")
    return detect_network_bursts(
        spikes,
        settings.network_burst_window_ms,
        settings.network_burst_min_spikes,
        min(settings.network_burst_min_channels, active),
    )


def spike_connectivity(
    recording: Recording, channels: list[int], settings: AnalysisSettings,
    measure: str | None = None,
) -> pd.DataFrame:
    """Matrix between channels that fired."""
    measure = measure or settings.spike_measure
    spikes = recording.spikes[recording.spikes["channel"].isin(channels)]
    active = [c for c in channels if (spikes["channel"] == c).any()]
    if len(active) < 2:
        raise ValueError("At least 2 channels with spikes are needed.")
    if measure == "STTC":
        return links.spike_time_tiling(
            spikes, settings.sttc_window_ms / 1000, recording.start_s,
            recording.duration_s, active,
        )
    counts = channel_activity_matrix(
        spikes, settings.bin_width_s, recording.start_s,
        None if recording.duration_is_estimated else recording.duration_s,
    ).reindex(columns=active, fill_value=0)
    if len(counts) < 3:
        raise ValueError("The recording is too short for this bin width.")
    return links.correlation(counts.to_numpy(float), active, measure.lower())


def signal_connectivity(
    recording: Recording, channels: list[int], settings: AnalysisSettings,
    measure: str | None = None,
) -> pd.DataFrame:
    """Matrix between signals in the chosen band. Slows the signal first."""
    measure = measure or settings.signal_measure
    if len(channels) < 2:
        raise ValueError("At least 2 channels are needed.")
    part = signal_part(recording, settings.max_signal_s).select(channels)
    data, rate = np.asarray(part.signals, float), part.sampling_rate_hz
    if part.missing_samples:
        raise ValueError("Fill or cut out the missing samples first.")
    band = settings.signal_band_hz
    if rate > 8 * band[1]:
        data, rate = downsample(data, rate, max(4 * band[1], 100.0))
    if measure == "wPLI":
        return links.debiased_wpli(data, channels, rate, band)
    if measure == "Coherence":
        return links.coherence(data, channels, rate, band)[0]
    if measure == "PLV":
        return links.phase_locking_value(data, channels, rate, band)
    return links.correlation(data, channels, measure.lower())


def run_analysis(
    recording: Recording, settings: AnalysisSettings | None = None
) -> AnalysisResult:
    """Run every analysis that suits the recording."""
    settings = settings or AnalysisSettings()
    channels = working_channels(recording)
    result = AnalysisResult(recording, settings, channels=channels)

    if recording.has_signals:
        _signal_results(result)
    else:
        result.skipped["Signal and frequency analysis"] = (
            "The recording holds spike times only."
        )
    _spike_results(result)
    if recording.modality == EEG and recording.has_signals:
        def matrix() -> pd.DataFrame:
            return signal_connectivity(recording, channels, settings)
        _connect(result, matrix, settings.signal_measure)
    return result


def _signal_results(result: AnalysisResult) -> None:
    settings = result.settings
    try:
        part = signal_part(result.recording, settings.max_signal_s)
        if part.missing_samples:
            raise ValueError(
                f"{part.missing_samples:,} samples are missing. Fill short "
                "gaps or select a range without gaps."
            )
        data = np.asarray(part.select(result.channels).signals, float)
        rate = part.sampling_rate_hz
        result.values["Analysed signal (s)"] = len(data) / rate
        quality = quality_table(
            data, rate, result.channels, settings.mains_hz,
            keep_spikes=result.recording.modality != EEG,
        )
        result.tables["channel_quality"] = quality
        for verdict in ("Good", "Check", "Poor"):
            result.values[f"Channels: {verdict.lower()}"] = int(
                (quality["quality"] == verdict).sum()
            )
        spectrum = frequency_summary(
            data, rate, result.channels,
            settings.bands_of(result.recording.modality),
            settings.resolution_hz,
        )
        result.spectrum = (spectrum["frequencies_hz"], spectrum["psd"])
        result.tables["band_power"] = spectrum["bands"]
        result.tables["dominant_frequency"] = spectrum["dominant"]
        result.tables["band_availability"] = spectrum["availability"]
    except ValueError as error:
        result.skipped["Signal and frequency analysis"] = str(error)


def _spike_results(result: AnalysisResult) -> None:
    recording, settings = result.recording, result.settings
    if recording.modality == EEG:
        result.skipped["Spike analysis"] = (
            "Scalp EEG does not show the spikes of single cells."
        )
        return
    if not recording.has_spikes and recording.can_resolve_spikes:
        part = signal_part(recording, settings.max_signal_s)
        if not part.missing_samples:
            spikes, waveforms = detect_spikes(
                part.select(result.channels).signals, part.sampling_rate_hz,
                result.channels, settings.spike_threshold_sd,
                settings.spike_polarity, start_s=float(part.times()[0]),
            )
            recording = result.recording = _with_spikes(
                part, spikes, waveforms, settings
            )
    if not recording.has_spikes:
        result.skipped["Spike analysis"] = "The recording has no spikes."
        return

    spikes = recording.spikes[
        recording.spikes["channel"].isin(result.channels)
    ]
    length = recording.duration_s
    if spikes.empty or length <= 0:
        result.skipped["Spike analysis"] = (
            "There are too few spikes to measure rates."
        )
        return
    rates = firing_rate_statistics(spikes, length)
    variation = local_variation(spikes)
    if not variation.empty:
        rates = rates.merge(variation, on="channel", how="left")
    bursts = channel_bursts(spikes, settings)
    result.tables.update({
        "spikes": spikes.reset_index(drop=True),
        "firing_rates": rates,
        "inter_spike_intervals": calculate_isi(spikes),
        "channel_bursts": bursts,
        "channel_burst_statistics": burst_statistics(spikes, bursts=bursts),
    })
    active = int(spikes["channel"].nunique())
    result.values.update({
        "Spikes": len(spikes),
        "Active channels": active,
        "Population rate (Hz)": len(spikes) / length,
        "Rate per active channel (Hz)": len(spikes) / length / active,
        "Channel bursts": len(bursts),
    })
    try:
        table = network_bursts(spikes, settings)
        result.tables["network_bursts"] = table
        result.tables["burst_participation"] = burst_participation(
            spikes, table, result.channels
        )
        summary = network_burst_summary(spikes, table, length)
        result.values["Network bursts"] = len(table)
        result.values["Network bursts per minute"] = (
            summary["bursts_per_minute"]
        )
        result.values["Mean network burst duration (ms)"] = (
            summary["mean_duration_ms"]
        )
    except ValueError as error:
        result.skipped["Network bursts"] = str(error)
    _connect(
        result,
        lambda: spike_connectivity(recording, result.channels, settings),
        settings.spike_measure,
    )


def _with_spikes(
    recording: Recording, spikes: pd.DataFrame,
    waveforms: list[dict[str, Any]], settings: AnalysisSettings,
) -> Recording:
    found = recording.with_signals(
        recording.signals,
        f"spikes detected at {settings.spike_threshold_sd:g} x noise "
        f"({settings.spike_polarity})",
    )
    found.spikes, found.waveforms = spikes, waveforms
    if found.modality != MEA:
        found.warnings.append(
            "Spikes were detected although the electrode type is not stated."
        )
    return found


def _connect(result: AnalysisResult, compute: Any, measure: str) -> None:
    try:
        matrix = compute()
        graph = links.build_graph(matrix, result.settings.edge_threshold)
        whole, nodes = links.graph_metrics(graph)
        result.tables["connectivity"] = matrix
        result.tables["graph_channels"] = nodes
        result.values[f"Mean {measure}"] = links.mean_connectivity(matrix)
        result.values["Connectivity measure"] = measure
        result.values["Graph density"] = whole.get("density", np.nan)
    except ValueError as error:
        result.skipped["Connectivity"] = str(error)
