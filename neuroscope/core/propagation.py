"""Which channels start network bursts and which follow."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuroscope.core.spike_analysis import validate_spikes

COLUMNS = [
    "channel", "bursts_joined", "joined_percent", "bursts_led",
    "led_percent", "median_delay_ms",
]


def burst_participation(
    spikes: pd.DataFrame, bursts: pd.DataFrame, channel_ids: list[int]
) -> pd.DataFrame:
    """
    Describe the part that every channel takes in network bursts.

    ``median_delay_ms`` is the time from the first spike of a burst to the
    channel's own first spike in it. A channel that fires all the time joins
    and leads bursts by chance, so compare with its firing rate. An early
    channel need not be the cause of a burst: electrodes see only a small
    part of the culture.
    """
    data = validate_spikes(spikes).sort_values("timestamp_s")
    times = data["timestamp_s"].to_numpy()
    channels = data["channel"].to_numpy()
    joined = dict.fromkeys(channel_ids, 0)
    led = dict.fromkeys(channel_ids, 0)
    delays: dict[int, list[float]] = {c: [] for c in channel_ids}

    for burst in bursts.itertuples():
        first = np.searchsorted(times, burst.start_s, side="left")
        last = np.searchsorted(times, burst.end_s, side="right")
        ids, where = np.unique(channels[first:last], return_index=True)
        for channel, index in zip(ids, where):
            if channel not in joined:
                continue
            delay = times[first + index] - times[first]
            joined[channel] += 1
            delays[channel].append(delay * 1000)
            if delay == 0:
                led[channel] += 1

    total = max(1, len(bursts))
    return pd.DataFrame([
        (
            c, joined[c], 100 * joined[c] / total, led[c],
            100 * led[c] / total,
            float(np.median(delays[c])) if delays[c] else np.nan,
        )
        for c in channel_ids
    ], columns=COLUMNS)
