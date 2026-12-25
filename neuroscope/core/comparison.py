"""
Compare recordings.

One recording per condition cannot show that a condition caused a change, so
this module describes differences and gives no p-values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuroscope.core.frequency import bands_for, frequency_summary
from neuroscope.core.network_analysis import (
    detect_network_bursts,
    network_burst_summary,
)
from neuroscope.core.recording import EEG, Recording
from neuroscope.core.signal_processing import robust_scale
from neuroscope.core.spike_analysis import firing_rate_by_channel

# Frequency comparison reads at most this much signal from each recording.
MAX_SIGNAL_S = 60.0


def overview(recording: Recording) -> dict[str, float | str]:
    """One column of the side-by-side table."""
    result: dict[str, float | str] = {
        "Origin": recording.origin,
        "Modality": recording.modality,
        "Duration (s)": recording.duration_s,
        "Channels": recording.channel_count,
        "Sampling rate (Hz)": recording.sampling_rate_hz or np.nan,
    }
    if recording.has_spikes and recording.modality != EEG:
        spikes, length = recording.spikes, recording.duration_s
        active = spikes["channel"].nunique()
        result["Spikes"] = len(spikes)
        result["Active channels"] = active
        if length > 0:
            result["Mean rate per active channel (Hz)"] = (
                len(spikes) / length / active
            )
            bursts = network_burst_summary(
                spikes,
                detect_network_bursts(
                    spikes, min_channels=max(2, min(5, active))
                ),
                length,
            )
            result["Network bursts per minute"] = bursts["bursts_per_minute"]
            result["Network burst duration (ms)"] = bursts["mean_duration_ms"]
    if recording.has_signals and recording.missing_samples == 0:
        spread = robust_scale(np.asarray(recording.signals, dtype=float))[1]
        result[f"Median channel spread ({recording.units})"] = float(
            np.median(spread)
        )
    return result


def cautions(recordings: list[Recording]) -> list[str]:
    """Differences between recordings that make a comparison unfair."""
    found = []

    def differs(values: list[object]) -> bool:
        return len(set(values)) > 1

    if differs([r.origin for r in recordings]):
        found.append(
            "The recordings differ in origin, for example simulated and "
            "recorded data."
        )
    if differs([r.modality for r in recordings]):
        found.append("The recordings come from different kinds of electrodes.")
    if differs([tuple(r.channel_ids) for r in recordings]):
        found.append(
            "The channels differ. Channel comparisons use those that all "
            "recordings share."
        )
    lengths = [r.duration_s for r in recordings]
    if min(lengths) > 0 and max(lengths) / min(lengths) > 1.2:
        found.append(
            "The durations differ by more than 20%. Longer recordings give "
            "steadier estimates and catch more rare events."
        )
    if differs([r.sampling_rate_hz for r in recordings if r.has_signals]):
        found.append("The sampling rates differ.")
    if differs([r.units for r in recordings if r.has_signals]):
        found.append("The units differ, so amplitudes cannot be compared.")
    if differs([tuple(r.history) for r in recordings]):
        found.append("The recordings were processed in different ways.")
    return found


def compare_channel_rates(
    first: Recording, second: Recording
) -> pd.DataFrame:
    """Firing rate of every shared channel in both recordings."""
    shared = [c for c in first.channel_ids if c in second.channel_ids]
    if not shared:
        raise ValueError("The recordings have no channel in common.")

    def rates(recording: Recording) -> pd.Series:
        if recording.duration_s <= 0:
            raise ValueError("A recording has no duration.")
        if not recording.has_spikes:
            return pd.Series(0.0, index=shared)
        table = firing_rate_by_channel(
            recording.spikes, recording.duration_s
        ).set_index("channel")["rate_hz"]
        return table.reindex(shared, fill_value=0.0)

    table = pd.DataFrame({
        "channel": shared,
        "first_hz": rates(first).to_numpy(),
        "second_hz": rates(second).to_numpy(),
    })
    table["difference_hz"] = table["second_hz"] - table["first_hz"]
    table["ratio"] = (
        table["second_hz"] / table["first_hz"].replace(0, np.nan)
    )
    return table


def compare_bands(recordings: dict[str, Recording]) -> pd.DataFrame:
    """
    Median band power over channels for each recording.

    Only bands that every recording can measure are listed.
    """
    parts = []
    for name, recording in recordings.items():
        if not recording.has_signals:
            raise ValueError(f"{name} has no signal.")
        count = int(MAX_SIGNAL_S * recording.sampling_rate_hz)
        result = frequency_summary(
            recording.signals[:count],
            recording.sampling_rate_hz,
            recording.channel_ids,
            bands_for(recording.modality),
        )
        table = result["bands"].groupby("band", sort=False)[
            ["power", "relative_power"]
        ].median().reset_index()
        parts.append(table.assign(recording=name))
    joined = pd.concat(parts, ignore_index=True)
    counts = joined.groupby("band")["recording"].nunique()
    shared = counts[counts == len(recordings)].index
    return joined[joined["band"].isin(shared)].reset_index(drop=True)
