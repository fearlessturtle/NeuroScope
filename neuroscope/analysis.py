"""
The functions of NeuroScope 3, with their names and arguments.

They now call the current analysis modules. New code should import those.
Unlike version 3, ``firing_rate_statistics`` divides by the length of the
recording instead of the time between a channel's own first and last spike,
and the interval between bursts runs from an end to the next start.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuroscope.core import network_analysis as network
from neuroscope.core import spike_analysis as spike


def clean_data(spikes: pd.DataFrame) -> pd.DataFrame:
    """Numeric, non-negative times and channels, sorted."""
    data = spikes[["timestamp_s", "channel"]].apply(
        pd.to_numeric, errors="coerce"
    )
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data["timestamp_s"] >= 0) & (data["channel"] >= 0)]
    return data.sort_values(["channel", "timestamp_s"], ignore_index=True)


def channel_rates(spikes: pd.DataFrame) -> pd.DataFrame:
    return spike.firing_rate_by_channel(clean_data(spikes))


def summarize_spikes(spikes: pd.DataFrame) -> dict[str, float]:
    return spike.firing_rate_summary(clean_data(spikes))


def calculate_isi(spikes: pd.DataFrame) -> pd.DataFrame:
    return spike.calculate_isi(clean_data(spikes))


def firing_rate_statistics(spikes: pd.DataFrame) -> pd.DataFrame:
    return spike.firing_rate_statistics(clean_data(spikes))


def instantaneous_firing_rate(spikes: pd.DataFrame) -> pd.DataFrame:
    return spike.instantaneous_firing_rate(clean_data(spikes))


def detect_bursts(
    spikes: pd.DataFrame, isi_threshold_s: float = 0.1, min_spikes: int = 3
) -> pd.DataFrame:
    return spike.detect_bursts(
        clean_data(spikes), isi_threshold_s * 1000, min_spikes
    )


def burst_statistics(
    spikes: pd.DataFrame, isi_threshold_s: float = 0.1
) -> pd.DataFrame:
    return spike.burst_statistics(clean_data(spikes), isi_threshold_s * 1000)


def spike_frequency_adaptation(spikes: pd.DataFrame) -> pd.DataFrame:
    return spike.spike_frequency_adaptation(clean_data(spikes))


def synchronization_matrix(
    spikes: pd.DataFrame, bin_width_s: float = 0.1
) -> pd.DataFrame:
    return network.channel_correlation_matrix(clean_data(spikes), bin_width_s)


def cross_correlation_matrix(
    spikes: pd.DataFrame, bin_width_s: float = 0.01
) -> pd.DataFrame:
    """Correlation of counts at zero lag, in shorter bins."""
    return network.channel_correlation_matrix(clean_data(spikes), bin_width_s)


def detect_rate_anomalies(
    spikes: pd.DataFrame, bin_width_s: float = 1.0, z_threshold: float = 2.5
) -> pd.DataFrame:
    return network.detect_rate_anomalies(
        clean_data(spikes), bin_width_s, z_threshold
    )
