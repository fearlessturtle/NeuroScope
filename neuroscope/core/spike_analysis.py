"""
Spike detection and single-channel spike statistics.

Spike tables have the columns ``timestamp_s`` and ``channel``. Rates divide by
the length of the recording. Pass ``duration_s`` whenever it is known: without
it, the time from the first to the last spike is used, which is too short.
"""

import numpy as np
import pandas as pd

from neuroscope.core.recording import MIN_SPIKE_SAMPLING_RATE_HZ
from neuroscope.core.signal_processing import (
    as_matrix,
    check_sampling_rate,
    filter_signals,
    robust_scale,
)


def validate_spikes(spikes):
    """Validate and clean the standard NeuroScope spike table."""

    required = {"timestamp_s", "channel"}

    if not required.issubset(spikes.columns):
        raise ValueError(
            "Data must contain timestamp_s and channel columns."
        )

    df = spikes[["timestamp_s", "channel"]].copy()

    df["timestamp_s"] = pd.to_numeric(
        df["timestamp_s"], errors="coerce"
    )
    df["channel"] = pd.to_numeric(
        df["channel"], errors="coerce"
    )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    df = df[
        (df["timestamp_s"] >= 0) &
        (df["channel"] >= 0)
    ]

    if not np.allclose(df["channel"], np.round(df["channel"])):
        raise ValueError("Channel identifiers must be integers.")

    df["channel"] = df["channel"].astype(int)

    return df.sort_values(
        ["channel", "timestamp_s"]
    ).reset_index(drop=True)


def calculate_isi(spikes):
    """Calculate inter-spike intervals in milliseconds per channel."""

    df = validate_spikes(spikes)

    df["previous_spike_s"] = (
        df.groupby("channel")["timestamp_s"].shift(1)
    )

    df["isi_ms"] = (
        df["timestamp_s"] - df["previous_spike_s"]
    ) * 1000

    return df.dropna(subset=["isi_ms"])[[
        "channel",
        "previous_spike_s",
        "timestamp_s",
        "isi_ms"
    ]].reset_index(drop=True)


def firing_rate_by_channel(spikes, duration_s=None):
    """
    Calculate mean firing rate per channel.

    If duration_s is supplied, it is used as the observation
    duration. Otherwise, the total observed timestamp span is used.
    """

    df = validate_spikes(spikes)

    columns = ["channel", "spike_count", "rate_hz"]

    if df.empty:
        return pd.DataFrame(columns=columns)

    if duration_s is None:
        duration_s = (
            df["timestamp_s"].max() -
            df["timestamp_s"].min()
        )

    if duration_s <= 0:
        raise ValueError("duration_s must be positive.")

    result = (
        df.groupby("channel")
        .size()
        .rename("spike_count")
        .reset_index()
    )

    result["rate_hz"] = (
        result["spike_count"] / duration_s
    )

    return result


def firing_rate_summary(spikes, duration_s=None):
    """Return overall spike and channel statistics."""

    df = validate_spikes(spikes)

    if df.empty:
        return {
            "event_count": 0,
            "active_channels": 0,
            "duration_s": 0.0,
            "mean_rate_hz": 0.0
        }

    if duration_s is None:
        duration_s = (
            df["timestamp_s"].max() -
            df["timestamp_s"].min()
        )

    if duration_s <= 0:
        raise ValueError("duration_s must be positive.")

    return {
        "event_count": int(len(df)),
        "active_channels": int(df["channel"].nunique()),
        "duration_s": float(duration_s),
        "mean_rate_hz": float(len(df) / duration_s)
    }


def instantaneous_firing_rate(spikes):
    """Calculate instantaneous firing rate from consecutive spikes."""

    isi = calculate_isi(spikes)

    if isi.empty:
        return pd.DataFrame(
            columns=[
                "channel",
                "timestamp_s",
                "instantaneous_rate_hz"
            ]
        )

    isi = isi[isi["isi_ms"] > 0].copy()

    isi["instantaneous_rate_hz"] = (
        1000 / isi["isi_ms"]
    )

    return isi[[
        "channel",
        "timestamp_s",
        "instantaneous_rate_hz"
    ]]


def detect_bursts(
    spikes,
    isi_threshold_ms=100,
    min_spikes=3
):
    """
    Detect bursts when consecutive spikes are separated
    by no more than isi_threshold_ms.
    """

    if isi_threshold_ms <= 0 or min_spikes < 2:
        raise ValueError("Invalid burst detection parameters.")

    df = validate_spikes(spikes)
    bursts = []

    for channel, group in df.groupby("channel"):
        times = group["timestamp_s"].to_numpy()

        if len(times) < min_spikes:
            continue

        start = 0

        for i in range(1, len(times) + 1):

            split = (
                i == len(times) or
                (times[i] - times[i - 1]) * 1000
                > isi_threshold_ms
            )

            if split:
                count = i - start

                if count >= min_spikes:
                    bursts.append({
                        "channel": int(channel),
                        "start_s": float(times[start]),
                        "end_s": float(times[i - 1]),
                        "duration_ms": float(
                            (times[i - 1] - times[start]) * 1000
                        ),
                        "spike_count": int(count)
                    })

                start = i

    return pd.DataFrame(
        bursts,
        columns=[
            "channel",
            "start_s",
            "end_s",
            "duration_ms",
            "spike_count"
        ]
    )


def waveform_features(waveforms):
    """Extract basic amplitude and energy features from waveforms."""

    results = []

    for index, record in enumerate(waveforms):

        samples = np.asarray(
            record["samples"],
            dtype=float
        )

        if samples.size == 0:
            continue

        peak_to_peak = float(
            np.max(samples) - np.min(samples)
        )

        results.append({
            "waveform_id": index,
            "timestamp_s": record.get("timestamp_s", np.nan),
            "channel": record.get("channel", -1),
            "minimum_uv": float(np.min(samples)),
            "maximum_uv": float(np.max(samples)),
            "peak_to_peak_uv": peak_to_peak,
            "mean_uv": float(np.mean(samples)),
            "rms_uv": float(np.sqrt(np.mean(samples ** 2))),
            "energy": float(np.sum(samples ** 2))
        })

    return pd.DataFrame(results)


def firing_rate_statistics(spikes, duration_s=None):
    """
    Firing rate and interval statistics for each channel.

    ``cv_isi`` is the interval SD divided by its mean: about 0 for a clock,
    1 for a Poisson process, above 1 for bursting. It needs 3 spikes.
    """

    rates = firing_rate_by_channel(spikes, duration_s)

    if rates.empty:
        return pd.DataFrame(columns=[
            "channel", "spike_count", "mean_rate_hz", "mean_isi_ms",
            "median_isi_ms", "isi_std_ms", "cv_isi"
        ])

    grouped = calculate_isi(spikes).groupby("channel")["isi_ms"]
    result = rates.rename(columns={"rate_hz": "mean_rate_hz"})

    for name, values in {
        "mean_isi_ms": grouped.mean(),
        "median_isi_ms": grouped.median(),
        "isi_std_ms": grouped.std(ddof=0),
    }.items():
        result[name] = result["channel"].map(values)

    result["cv_isi"] = (
        result["isi_std_ms"] / result["mean_isi_ms"].replace(0, np.nan)
    ).where(result["spike_count"] >= 3)

    return result


def burst_statistics(
    spikes, isi_threshold_ms=100, min_spikes=3, bursts=None
):
    """
    Summarize the bursts of each channel.

    The inter-burst interval runs from the end of one burst to the start of
    the next. Pass ``bursts`` to summarize the result of another method.
    """

    if bursts is None:
        bursts = detect_bursts(spikes, isi_threshold_ms, min_spikes)
    rows = []

    for channel, group in bursts.groupby("channel"):
        gaps = (
            group["start_s"].to_numpy()[1:] - group["end_s"].to_numpy()[:-1]
        )
        rows.append({
            "channel": int(channel),
            "burst_count": len(group),
            "mean_burst_duration_ms": group["duration_ms"].mean(),
            "max_burst_duration_ms": group["duration_ms"].max(),
            "mean_spikes_per_burst": group["spike_count"].mean(),
            "mean_interburst_interval_s": (
                gaps.mean() if len(gaps) else np.nan
            )
        })

    return pd.DataFrame(rows, columns=[
        "channel", "burst_count", "mean_burst_duration_ms",
        "max_burst_duration_ms", "mean_spikes_per_burst",
        "mean_interburst_interval_s"
    ])


def detect_bursts_max_interval(
    spikes,
    start_isi_ms=170.0,
    end_isi_ms=300.0,
    min_gap_ms=200.0,
    min_duration_ms=10.0,
    min_spikes=3,
):
    """
    Detect bursts of single channels with the MaxInterval method.

    A burst starts at an interval below ``start_isi_ms`` and goes on until
    one exceeds ``end_isi_ms``. Bursts closer than ``min_gap_ms`` are joined,
    then short ones are dropped. The defaults are those listed by Cotterill
    et al. (2016) for cultured networks. Tune them for each preparation.
    """

    if not 0 < start_isi_ms <= end_isi_ms or min_spikes < 2:
        raise ValueError("Invalid burst detection parameters.")

    df = validate_spikes(spikes)
    rows = []

    for channel, group in df.groupby("channel"):
        times = group["timestamp_s"].to_numpy()
        gaps = np.diff(times) * 1000
        found = []
        index = 0

        while index < len(gaps):
            if gaps[index] >= start_isi_ms:
                index += 1
                continue
            last = index + 1
            while last < len(times) - 1 and gaps[last] <= end_isi_ms:
                last += 1
            if found and (times[index] - times[found[-1][1]]) * 1000 < (
                min_gap_ms
            ):
                found[-1] = (found[-1][0], last)
            else:
                found.append((index, last))
            index = last

        for first, last in found:
            length = (times[last] - times[first]) * 1000
            if last - first + 1 >= min_spikes and length >= min_duration_ms:
                rows.append({
                    "channel": int(channel),
                    "start_s": float(times[first]),
                    "end_s": float(times[last]),
                    "duration_ms": float(length),
                    "spike_count": int(last - first + 1)
                })

    return pd.DataFrame(rows, columns=[
        "channel", "start_s", "end_s", "duration_ms", "spike_count"
    ])


def local_variation(spikes, refractory_ms=5.0, min_intervals=50):
    """
    LvR of each channel (Shinomoto et al., 2009): irregularity of firing
    that slow changes in rate barely affect.

    About 0 for regular, 1 for Poisson and above 1 for bursty firing.
    Channels with fewer than ``min_intervals`` intervals give NaN.
    """

    rows = []

    for channel, group in calculate_isi(spikes).groupby("channel"):
        gaps = group["isi_ms"].to_numpy()
        value = np.nan

        if len(gaps) >= max(2, min_intervals):
            total = gaps[:-1] + gaps[1:]
            keep = total > 0
            total = total[keep]
            product = (gaps[:-1] * gaps[1:])[keep]
            value = float(3 / len(total) * np.sum(
                (1 - 4 * product / total ** 2)
                * (1 + 4 * refractory_ms / total)
            ))

        rows.append({"channel": int(channel), "lvr": value})

    return pd.DataFrame(rows, columns=["channel", "lvr"])


def spike_frequency_adaptation(spikes):
    """
    Compare the first and last third of each channel's intervals.

    A positive index means that firing slowed down. This is a trend over the
    whole recording, not the response to a controlled stimulus that the term
    describes in single-cell work.
    """

    rows = []

    for channel, group in calculate_isi(spikes).groupby("channel"):
        intervals = group["isi_ms"].to_numpy()

        if len(intervals) < 2:
            continue

        third = max(1, len(intervals) // 3)
        first = intervals[:third].mean()
        last = intervals[-third:].mean()

        rows.append({
            "channel": int(channel),
            "initial_isi_ms": first,
            "final_isi_ms": last,
            "adaptation_index": (
                (last - first) / first if first > 0 else np.nan
            )
        })

    return pd.DataFrame(rows, columns=[
        "channel", "initial_isi_ms", "final_isi_ms", "adaptation_index"
    ])


def detect_spikes(
    signals,
    sampling_rate_hz,
    channel_ids=None,
    threshold_sd=5.0,
    polarity="negative",
    refractory_ms=1.0,
    band_hz=(300.0, 3000.0),
    ignore=None,
    start_s=0.0,
    waveform_ms=(1.0, 2.0),
    max_waveforms=100_000,
):
    """
    Detect spikes in voltage by threshold crossing.

    The signal is band-passed, and the noise SD of each channel is estimated
    as median(|x|) / 0.6745, which spikes barely affect (Quiroga et al.,
    2004). A spike is the largest point of each crossing of
    ``threshold_sd`` times that value. After a spike, a channel ignores
    smaller peaks for ``refractory_ms``.

    ``ignore`` is an optional mask of samples, such as artifacts.

    Returns the spike table (with the peak amplitude) and the filtered
    waveforms. Spikes are per electrode. They are not sorted into neurons.
    """

    data = as_matrix(signals)
    rate = check_sampling_rate(sampling_rate_hz)

    if rate < MIN_SPIKE_SAMPLING_RATE_HZ:
        raise ValueError(
            f"Spikes cannot be detected at {rate:g} Hz. At least "
            f"{MIN_SPIKE_SAMPLING_RATE_HZ:,} Hz is needed."
        )
    if polarity not in ("negative", "positive", "both"):
        raise ValueError(f"Unknown polarity: {polarity}")
    if threshold_sd <= 0 or refractory_ms < 0:
        raise ValueError("Invalid spike detection parameters.")

    ids = list(range(data.shape[1])) if channel_ids is None else channel_ids
    low, high = band_hz
    filtered = filter_signals(
        data, rate, "bandpass", low, min(high, 0.45 * rate), order=3
    )
    noise = robust_scale(filtered)[1]

    gap = int(round(refractory_ms / 1000 * rate))
    before = int(round(waveform_ms[0] / 1000 * rate))
    after = int(round(waveform_ms[1] / 1000 * rate))
    rows, waveforms = [], []

    for column, channel in enumerate(ids):
        trace = filtered[:, column]

        if noise[column] <= 0:
            continue

        height = {
            "negative": -trace, "positive": trace, "both": np.abs(trace)
        }[polarity]
        above = height > threshold_sd * noise[column]

        if ignore is not None:
            above &= ~np.asarray(ignore, dtype=bool)[:, column]

        edges = np.diff(np.concatenate([[0], above.astype(np.int8), [0]]))
        peaks = [
            start + int(np.argmax(height[start:stop]))
            for start, stop in zip(
                np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            )
        ]

        kept = []
        for peak in peaks:
            if kept and peak - kept[-1] <= gap:
                if height[peak] > height[kept[-1]]:
                    kept[-1] = peak
                continue
            kept.append(peak)

        for peak in kept:
            time = start_s + peak / rate
            rows.append((time, channel, trace[peak]))
            if peak >= before and peak + after <= len(trace):
                waveforms.append({
                    "timestamp_s": time,
                    "channel": channel,
                    "samples": trace[peak - before:peak + after].copy()
                })

    table = pd.DataFrame(
        rows, columns=["timestamp_s", "channel", "amplitude"]
    ).astype({"timestamp_s": float, "channel": int, "amplitude": float})
    table = table.sort_values(
        ["timestamp_s", "channel"], ignore_index=True
    )
    table.attrs["noise_sd"] = {
        int(channel): float(value) for channel, value in zip(ids, noise)
    }
    waveforms.sort(key=lambda w: (w["timestamp_s"], w["channel"]))
    return table, waveforms[:max_waveforms]
