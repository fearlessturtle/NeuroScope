"""
Population activity and synchrony from spike events.

Functions that bin spikes accept ``start_s`` and ``duration_s``. Give them
when they are known, so that silent time at either end of the recording is
counted. Otherwise bins run from the first to the last spike.
"""

import numpy as np
import pandas as pd


def _prepare_data(spikes):
    required = {"timestamp_s", "channel"}

    if not required.issubset(spikes.columns):
        raise ValueError(
            "Data must contain timestamp_s and channel."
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

    return df.sort_values("timestamp_s").reset_index(drop=True)


def _bin_edges(df, bin_width_s, start_s, duration_s):
    """Edges of equal bins that cover the recording."""

    if bin_width_s <= 0:
        raise ValueError("bin_width_s must be positive.")

    first = float(df["timestamp_s"].min())
    last = float(df["timestamp_s"].max())

    if duration_s:
        start = float(start_s or 0.0)
        end = max(start + float(duration_s), last)
    else:
        start, end = first, last

    # The small margin stops rounding from adding an empty last bin.
    count = max(1, int(np.ceil((end - start) / bin_width_s - 1e-9)))

    if count > 5_000_000:
        raise ValueError(
            "The bins are too short for a recording of this length."
        )

    return start + np.arange(count + 1) * bin_width_s


def channel_activity_matrix(
    spikes, bin_width_s=0.1, start_s=None, duration_s=None
):
    """
    Create a matrix of spike counts.
    Rows = time bins, columns = neural channels.
    """

    if bin_width_s <= 0:
        raise ValueError("bin_width_s must be positive.")

    df = _prepare_data(spikes)

    if df.empty:
        return pd.DataFrame()

    edges = _bin_edges(df, bin_width_s, start_s, duration_s)

    channels = sorted(df["channel"].unique())

    matrix = {}

    for channel in channels:
        times = df.loc[
            df["channel"] == channel,
            "timestamp_s"
        ].to_numpy()

        counts, _ = np.histogram(times, bins=edges)

        matrix[int(channel)] = counts

    time_labels = edges[:-1]

    result = pd.DataFrame(
        matrix,
        index=np.round(time_labels, 4)
    )

    result.index.name = "time_s"

    return result


def population_firing_rate(
    spikes, bin_width_s=0.1, start_s=None, duration_s=None
):
    """
    Calculate total network firing rate in each time bin.
    """

    if bin_width_s <= 0:
        raise ValueError("bin_width_s must be positive.")

    df = _prepare_data(spikes)

    if df.empty:
        return pd.DataFrame(
            columns=["time_s", "spike_count", "rate_hz"]
        )

    edges = _bin_edges(df, bin_width_s, start_s, duration_s)

    counts, edges = np.histogram(
        df["timestamp_s"],
        bins=edges
    )

    return pd.DataFrame({
        "time_s": edges[:-1],
        "spike_count": counts,
        "rate_hz": counts / bin_width_s
    })


def channel_correlation_matrix(
    spikes, bin_width_s=0.1, start_s=None, duration_s=None
):
    """
    Pearson correlation between binned channel spike counts.
    This measures zero-lag activity correlation, not lagged
    cross-correlation.
    """

    matrix = channel_activity_matrix(
        spikes,
        bin_width_s,
        start_s,
        duration_s
    )

    if matrix.empty or matrix.shape[1] < 2:
        return pd.DataFrame()

    return matrix.corr().fillna(0)


def network_synchronization_index(
    spikes,
    bin_width_s=0.1,
    start_s=None,
    duration_s=None
):
    """
    Calculate mean pairwise zero-lag correlation
    between active channels.
    """

    correlation = channel_correlation_matrix(
        spikes,
        bin_width_s,
        start_s,
        duration_s
    )

    if correlation.empty or correlation.shape[1] < 2:
        return {
            "synchronization_index": np.nan,
            "channel_pairs": 0
        }

    values = correlation.to_numpy()

    upper = values[
        np.triu_indices_from(values, k=1)
    ]

    upper = upper[np.isfinite(upper)]

    return {
        "synchronization_index": (
            float(np.mean(upper))
            if len(upper) else np.nan
        ),
        "channel_pairs": int(len(upper))
    }


def network_summary(spikes, duration_s=None):
    """
    Summarize the recorded neural network.

    duration_s is the length of the recording. When it is not known,
    the time from the first to the last spike is used.
    """

    df = _prepare_data(spikes)

    if df.empty:
        return {
            "total_spikes": 0,
            "active_channels": 0,
            "network_duration_s": 0.0,
            "mean_population_rate_hz": 0.0
        }

    duration = float(
        duration_s or
        df["timestamp_s"].max() -
        df["timestamp_s"].min()
    )

    return {
        "total_spikes": int(len(df)),
        "active_channels": int(df["channel"].nunique()),
        "network_duration_s": duration,
        "mean_population_rate_hz": (
            float(len(df) / duration)
            if duration > 0 else 0.0
        )
    }


NETWORK_BURST_COLUMNS = [
    "start_s", "end_s", "duration_ms", "spike_count", "channel_count",
    "peak_rate_hz", "interval_before_s"
]


def network_burst_window(spikes, min_spikes=10):
    """
    Find the window that separates bursts from background firing.

    Looks at the time taken by every run of ``min_spikes`` pooled spikes. In
    a bursting network its histogram, on a log scale, has one peak for runs
    inside bursts and one for runs outside. The lowest point between them is
    the window (Bakkum et al., 2014). Returns it in milliseconds, or None if
    there is no clear valley, which means that no bursts can be identified.
    """

    times = np.sort(_prepare_data(spikes)["timestamp_s"].to_numpy())

    if len(times) < 10 * min_spikes:
        return None

    span = times[min_spikes - 1:] - times[:len(times) - min_spikes + 1]
    span = np.log10(np.maximum(span, 1e-4))

    if np.ptp(span) < 0.2:
        return None

    counts, edges = np.histogram(
        span, bins=np.arange(span.min() - 0.3, span.max() + 0.35, 0.05)
    )
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    smooth = np.convolve(counts, kernel / kernel.sum(), mode="same")
    peaks = [
        i for i in range(1, len(smooth) - 1)
        if smooth[i - 1] < smooth[i] >= smooth[i + 1]
        and smooth[i] >= 0.05 * smooth.max()
    ]
    best = None

    for left, right in zip(peaks, peaks[1:]):
        valley = left + int(np.argmin(smooth[left:right + 1]))
        depth = smooth[valley] / min(smooth[left], smooth[right])
        if depth <= 0.5 and (best is None or depth < best[0]):
            best = depth, valley

    if best is None:
        return None

    middle = (edges[best[1]] + edges[best[1] + 1]) / 2
    return float(10 ** middle * 1000)


def detect_network_bursts(
    spikes, window_ms=None, min_spikes=10, min_channels=5
):
    """
    Find short periods when many channels fire together.

    Spikes of all channels are pooled. A burst is a stretch in which every
    spike belongs to a run of ``min_spikes`` spikes within ``window_ms``
    (the ISI_N idea of Bakkum et al., 2014) and at least ``min_channels``
    channels take part. ``interval_before_s`` runs from the end of the
    previous burst.

    With ``window_ms=None`` the window comes from ``network_burst_window``,
    and no bursts are reported when it finds none. A fixed window that is
    too long for a busy recording merges bursts with the background.

    The result depends on the parameters. Choose them for the culture and
    the number of active channels, and keep them fixed when comparing.
    """

    if (window_ms is not None and window_ms <= 0) or min_spikes < 2 or min_channels < 1:
        raise ValueError("Invalid network burst parameters.")

    df = _prepare_data(spikes)
    times = df["timestamp_s"].to_numpy()
    channels = df["channel"].to_numpy()
    empty = pd.DataFrame(columns=NETWORK_BURST_COLUMNS, dtype=float)

    if len(times) < min_spikes:
        return empty

    if window_ms is None:
        window_ms = network_burst_window(df, min_spikes)

        if window_ms is None:
            return empty

    span = times[min_spikes - 1:] - times[:len(times) - min_spikes + 1]
    dense = np.flatnonzero(span <= window_ms / 1000)

    if len(dense) == 0:
        return empty

    # Runs that share a spike belong to the same burst.
    breaks = np.flatnonzero(np.diff(dense) >= min_spikes)
    firsts = dense[np.concatenate([[0], breaks + 1])]
    lasts = dense[np.concatenate([breaks, [len(dense) - 1]])]
    lasts = lasts + min_spikes - 1

    rows = []

    for first, last in zip(firsts, lasts):
        active = len(np.unique(channels[first:last + 1]))

        if active < min_channels:
            continue

        inside = times[first:last + 1]
        in_window = np.searchsorted(
            inside, inside + 0.01, side="right"
        ) - np.arange(len(inside))

        rows.append({
            "start_s": times[first],
            "end_s": times[last],
            "duration_ms": (times[last] - times[first]) * 1000,
            "spike_count": int(last - first + 1),
            "channel_count": active,
            "peak_rate_hz": in_window.max() / 0.01,
            "interval_before_s": (
                times[first] - rows[-1]["end_s"] if rows else np.nan
            )
        })

    return pd.DataFrame(rows, columns=NETWORK_BURST_COLUMNS)


def network_burst_summary(spikes, bursts, duration_s):
    """Rate, length and spacing of network bursts over a recording."""

    if bursts.empty:
        return {
            "burst_count": 0,
            "bursts_per_minute": 0.0,
            "mean_duration_ms": np.nan,
            "mean_interval_s": np.nan,
            "cv_interval": np.nan,
            "spikes_in_bursts_percent": 0.0
        }

    gaps = bursts["interval_before_s"].dropna()

    return {
        "burst_count": len(bursts),
        "bursts_per_minute": (
            len(bursts) / duration_s * 60 if duration_s > 0 else np.nan
        ),
        "mean_duration_ms": float(bursts["duration_ms"].mean()),
        "mean_interval_s": float(gaps.mean()) if len(gaps) else np.nan,
        "cv_interval": (
            float(gaps.std(ddof=0) / gaps.mean())
            if len(gaps) >= 2 and gaps.mean() > 0 else np.nan
        ),
        "spikes_in_bursts_percent": float(
            bursts["spike_count"].sum() / len(spikes) * 100
        )
    }


def detect_rate_anomalies(
    spikes, bin_width_s=1.0, z_threshold=2.5, start_s=None, duration_s=None
):
    """
    Find time bins whose spike count is far from the recording's mean.

    A z-score assumes roughly normal counts. With few spikes per bin, or a
    bursting culture, unusual bins are expected and mean little.
    """

    if z_threshold <= 0:
        raise ValueError("z_threshold must be positive.")

    rate = population_firing_rate(
        spikes, bin_width_s, start_s, duration_s
    )
    columns = ["window_start_s", "event_count", "z_score"]
    counts = rate["spike_count"].to_numpy(dtype=float)

    if len(counts) == 0 or counts.std() == 0:
        return pd.DataFrame(columns=columns)

    scores = (counts - counts.mean()) / counts.std()
    unusual = np.abs(scores) >= z_threshold

    return pd.DataFrame({
        "window_start_s": rate["time_s"].to_numpy()[unusual],
        "event_count": counts[unusual].astype(int),
        "z_score": scores[unusual]
    })
