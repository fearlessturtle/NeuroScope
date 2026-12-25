"""
Functional connectivity between channels, and graph measures.

Everything here is a statistical dependence between signals. None of it shows
a synapse, a direction or a cause: a shared input, volume conduction or a
common reference produce the same numbers.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.stats import rankdata

from neuroscope.core.signal_processing import (
    as_matrix,
    check_sampling_rate,
    filter_signals,
)


def _frame(values: np.ndarray, channel_ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame(values, index=channel_ids, columns=channel_ids)


def _check_channels(data: np.ndarray, channel_ids: list[int]) -> None:
    if data.shape[1] < 2:
        raise ValueError("Connectivity needs at least 2 channels.")
    if len(channel_ids) != data.shape[1]:
        raise ValueError("There must be one identifier per channel.")


def correlation(
    data: np.ndarray, channel_ids: list[int], method: str = "pearson"
) -> pd.DataFrame:
    """
    Zero-lag correlation of samples or of binned spike counts.

    pearson: linear relation. spearman: any steadily rising or falling
    relation, less affected by outliers. Constant channels give NaN.
    """
    data = as_matrix(data)
    _check_channels(data, channel_ids)
    if method == "spearman":
        data = rankdata(data, axis=0)
    elif method != "pearson":
        raise ValueError(f"Unknown correlation method: {method}")

    centred = data - data.mean(axis=0)
    size = np.sqrt((centred ** 2).sum(axis=0))
    flat = np.ptp(data, axis=0) == 0
    size[flat] = np.nan
    values = np.clip((centred / size).T @ (centred / size), -1, 1)
    return _frame(values, channel_ids)


def cross_correlation(
    first: np.ndarray, second: np.ndarray, max_lag: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalized cross-correlation of two signals for lags up to ``max_lag``.

    A peak at a positive lag means that ``second`` follows ``first``.
    """
    pair = as_matrix(np.column_stack([first, second]))
    lags, values = _lagged(pair, max_lag)
    return lags, values[:, 0, 1]


def _lagged(data: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    count = len(data)
    if not 0 <= max_lag < count:
        raise ValueError("The largest lag must be shorter than the signal.")
    centred = data - data.mean(axis=0)
    size = np.sqrt((centred ** 2).sum(axis=0))
    size[np.ptp(data, axis=0) == 0] = np.nan
    scaled = centred / size

    lags = np.arange(-max_lag, max_lag + 1)
    values = np.empty((len(lags), data.shape[1], data.shape[1]))
    for index, lag in enumerate(range(max_lag + 1)):
        part = scaled[:count - lag].T @ scaled[lag:]
        values[max_lag + index] = part
        values[max_lag - index] = part.T
    return lags, values


def peak_cross_correlation(
    data: np.ndarray,
    channel_ids: list[int],
    sampling_rate_hz: float,
    max_lag_s: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strongest cross-correlation of each pair and the lag where it occurs.

    A positive lag at row A, column B means that B follows A. A consistent
    lag is an order in time, not evidence that A drives B. Searching many
    lags raises the value expected by chance.
    """
    data = as_matrix(data)
    _check_channels(data, channel_ids)
    rate = check_sampling_rate(sampling_rate_hz)
    lags, values = _lagged(data, int(round(max_lag_s * rate)))

    # Equal peaks are resolved to the shortest lag.
    order = np.argsort(np.abs(lags), kind="stable")
    size = np.where(np.isfinite(values), np.abs(values), -1)[order]
    best = order[np.argmax(np.round(size, 12), axis=0)]
    rows, columns = np.indices(best.shape)
    peak = values[best, rows, columns]
    lag_s = np.where(np.isfinite(peak), lags[best] / rate, np.nan)
    return _frame(peak, channel_ids), _frame(lag_s, channel_ids)


def _segment_spectra(
    data: np.ndarray,
    rate: float,
    band_hz: tuple[float, float],
    window_s: float | None,
) -> tuple[np.ndarray, int]:
    """
    Fourier transform of half-overlapping Hann windows within a band.

    Returns windows x frequencies x channels, and the window length.
    """
    low, high = band_hz
    if not 0 < low < high < rate / 2:
        raise ValueError(f"The band must lie between 0 and {rate / 2:g} Hz.")

    # At least 4 cycles of the slowest rhythm and 3 steps inside the band.
    if window_s is None:
        window_s = max(4 / low, 3 / (high - low))
    length = int(round(window_s * rate))
    if length < 8:
        raise ValueError("The window is too short.")
    starts = range(0, len(data) - length + 1, max(1, length // 2))
    if len(starts) < 4:
        raise ValueError(
            f"The recording is too short: from {low:g} Hz, at least "
            f"{2.5 * window_s:g} s are needed."
        )
    frequencies = np.fft.rfftfreq(length, 1 / rate)
    inside = (frequencies >= low) & (frequencies <= high)
    if not inside.any():
        raise ValueError("The window is too short for this band.")
    window = np.hanning(length)[:, None]
    return np.stack([
        np.fft.rfft(
            (part - part.mean(axis=0)) * window, axis=0
        )[inside]
        for part in (data[s:s + length] for s in starts)
    ]), length


def coherence(
    data: np.ndarray,
    channel_ids: list[int],
    sampling_rate_hz: float,
    band_hz: tuple[float, float],
    window_s: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Magnitude-squared coherence averaged over a frequency band.

    0 is no linear relation at those frequencies and 1 is a perfect one.
    Coherence is biased upwards when few windows are averaged. ``details``
    gives their number and ``chance_level``, the value that a single
    frequency of two unrelated signals exceeds 5% of the time.
    """
    data = as_matrix(data)
    _check_channels(data, channel_ids)
    rate = check_sampling_rate(sampling_rate_hz)
    spectra, length = _segment_spectra(data, rate, band_hz, window_s)
    cross = np.zeros(
        (spectra.shape[1], data.shape[1], data.shape[1]), dtype=complex
    )
    for part in spectra:
        cross += np.einsum("fi,fj->fij", part, part.conj())

    power = np.einsum("fii->fi", cross).real
    bottom = power[:, :, None] * power[:, None, :]
    flat = np.ptp(data, axis=0) == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        values = (np.abs(cross) ** 2 / bottom).mean(axis=0)
    values[flat, :] = values[:, flat] = np.nan

    # Hann windows that overlap by half are almost independent.
    effective = max(2.0, 1 + (len(spectra) - 1) * 0.95)
    return _frame(np.clip(values, 0, 1), channel_ids), {
        "window_s": length / rate,
        "window_count": len(spectra),
        "frequency_count": spectra.shape[1],
        "chance_level": float(1 - 0.05 ** (1 / (effective - 1))),
    }


def phase_locking_value(
    data: np.ndarray,
    channel_ids: list[int],
    sampling_rate_hz: float,
    band_hz: tuple[float, float],
) -> pd.DataFrame:
    """
    Phase-locking value within a narrow band (after Lachaux et al., 1999).

    The length of the mean phase difference vector over time: 1 when the
    difference stays constant, near 0 when it drifts evenly. Phase only has
    a clear meaning in a narrow band. A signal picked up by both electrodes
    gives a high value without any interaction. Here the average runs over
    time in one recording. The original method averages over trials.
    """
    data = as_matrix(data)
    _check_channels(data, channel_ids)
    rate = check_sampling_rate(sampling_rate_hz)
    low, high = band_hz
    cycles = len(data) / rate * low
    if cycles < 10:
        raise ValueError(
            f"The recording is too short: phase locking from {low:g} Hz "
            f"needs at least {10 / low:g} s."
        )
    flat = np.ptp(data, axis=0) == 0
    filtered = filter_signals(data, rate, "bandpass", low, high, order=2)
    analytic = hilbert(filtered, axis=0)

    # The filter and the Hilbert transform distort both ends.
    trim = min(int(rate / low), len(data) // 10)
    analytic = analytic[trim:len(analytic) - trim]
    size = np.abs(analytic)
    unit = np.divide(
        analytic, size, out=np.zeros_like(analytic), where=size > 0
    )
    values = np.abs(unit.conj().T @ unit) / len(unit)
    values[flat, :] = values[:, flat] = np.nan
    return _frame(np.clip(values, 0, 1), channel_ids)


def debiased_wpli(
    data: np.ndarray,
    channel_ids: list[int],
    sampling_rate_hz: float,
    band_hz: tuple[float, float],
    window_s: float | None = None,
) -> pd.DataFrame:
    """
    Debiased weighted phase lag index squared (after Vinck et al., 2011).

    Only counts phase differences other than 0 and 180 degrees, so a signal
    that reaches two electrodes at the same instant does not add to it. It
    therefore also misses true interactions without a delay. Unrelated
    signals give values around 0, including small negative ones.
    """
    data = as_matrix(data)
    _check_channels(data, channel_ids)
    rate = check_sampling_rate(sampling_rate_hz)
    spectra, _ = _segment_spectra(data, rate, band_hz, window_s)
    total = np.zeros((spectra.shape[1], data.shape[1], data.shape[1]))
    size, square = np.zeros_like(total), np.zeros_like(total)
    for part in spectra:
        imaginary = np.einsum("fi,fj->fij", part, part.conj()).imag
        total += imaginary
        size += np.abs(imaginary)
        square += imaginary ** 2
    bottom = size ** 2 - square
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(
            bottom > 0, (total ** 2 - square) / bottom, np.nan
        )
    flat = np.ptp(data, axis=0) == 0
    result = np.full((data.shape[1],) * 2, np.nan)
    moving = np.ix_(~flat, ~flat)
    result[moving] = values[:, ~flat][:, :, ~flat].mean(axis=0)
    np.fill_diagonal(result, np.nan)
    return _frame(result, channel_ids)


def spike_time_tiling(
    spikes: pd.DataFrame,
    window_s: float = 0.05,
    start_s: float = 0.0,
    duration_s: float | None = None,
    channels: list[int] | None = None,
) -> pd.DataFrame:
    """
    Spike time tiling coefficient of each pair (Cutts & Eglen, 2014).

    Counts spikes of one channel within ``window_s`` of a spike of the
    other, corrected for the share of time covered by those windows. Unlike
    correlation of binned counts, it does not depend on the firing rate.
    Runs from -1 to 1; 0 is what unrelated trains give.
    """
    if window_s <= 0:
        raise ValueError("The window must be positive.")
    ids = (
        sorted(int(c) for c in spikes["channel"].unique())
        if channels is None else list(channels)
    )
    if len(ids) < 2:
        raise ValueError("Connectivity needs at least 2 channels.")
    end = (
        float(spikes["timestamp_s"].max())
        if duration_s is None else start_s + duration_s
    )
    if end <= start_s:
        raise ValueError("The recording length must be positive.")

    trains = {
        c: np.sort(
            spikes.loc[spikes["channel"] == c, "timestamp_s"].to_numpy(float)
        )
        for c in ids
    }

    def covered(times: np.ndarray) -> float:
        if len(times) == 0:
            return np.nan
        left = np.maximum(times - window_s, start_s)
        right = np.minimum(times + window_s, end)
        overlap = np.maximum(0, right[:-1] - left[1:])
        return float(((right - left).sum() - overlap.sum()) / (end - start_s))

    def near(times: np.ndarray, others: np.ndarray) -> float:
        place = np.searchsorted(others, times)
        gap = np.minimum(
            np.abs(times - others[np.maximum(place - 1, 0)]),
            np.abs(others[np.minimum(place, len(others) - 1)] - times),
        )
        # The margin keeps spikes exactly one window apart inside it.
        return float(np.mean(gap <= window_s + 1e-9))

    share = {c: covered(trains[c]) for c in ids}
    values = np.full((len(ids), len(ids)), np.nan)
    for i, a in enumerate(ids):
        if len(trains[a]) == 0:
            continue
        values[i, i] = 1.0
        for j in range(i + 1, len(ids)):
            b = ids[j]
            if len(trains[b]) == 0:
                continue
            total = 0.0
            for one, other in ((a, b), (b, a)):
                p, t = near(trains[one], trains[other]), share[other]
                bottom = 1 - p * t
                total += 1.0 if bottom <= 0 else (p - t) / bottom
            values[i, j] = values[j, i] = total / 2
    return _frame(values, ids)


def shuffle_threshold(
    data: np.ndarray,
    channel_ids: list[int],
    method: str = "pearson",
    shuffles: int = 200,
    level: float = 0.95,
    seed: int = 0,
) -> float:
    """
    Correlation size that unrelated channels rarely reach.

    Each channel is rotated in time by its own random amount. That keeps its
    rate and rhythm but breaks the timing between channels. The largest
    absolute correlation over all pairs is noted for every shuffle, and the
    ``level`` quantile of these is returned, so it accounts for the number
    of pairs tested.
    """
    data = as_matrix(data)
    _check_channels(data, channel_ids)
    if len(data) < 20:
        raise ValueError("At least 20 time points are needed to shuffle.")
    if shuffles < 20:
        raise ValueError("Use at least 20 shuffles.")
    moving = data[:, np.ptp(data, axis=0) > 0]
    if moving.shape[1] < 2:
        raise ValueError("At least 2 channels must vary over time.")
    if method == "spearman":
        moving = rankdata(moving, axis=0)

    random = np.random.default_rng(seed)
    upper = np.triu_indices(moving.shape[1], k=1)
    ids = list(range(moving.shape[1]))
    largest = []
    for _ in range(shuffles):
        shifts = random.integers(0, len(moving), moving.shape[1])
        rotated = np.column_stack([
            np.roll(moving[:, c], shift) for c, shift in enumerate(shifts)
        ])
        values = correlation(rotated, ids).to_numpy()[upper]
        largest.append(np.nanmax(np.abs(values)))
    return float(np.quantile(largest, level))


def mean_connectivity(matrix: pd.DataFrame) -> float:
    """Mean over all channel pairs, or NaN when there are none."""
    values = matrix.to_numpy()[np.triu_indices(len(matrix), k=1)]
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def build_graph(matrix: pd.DataFrame, threshold: float) -> nx.Graph:
    """
    Link channels whose connectivity is at least ``threshold`` in size.

    ``weight`` is the absolute value and ``correlation`` keeps the sign.
    """
    if threshold < 0:
        raise ValueError("The threshold must not be negative.")
    graph = nx.Graph()
    graph.add_nodes_from(int(c) for c in matrix.index)
    values = matrix.to_numpy()
    for i, j in zip(*np.triu_indices(len(matrix), k=1)):
        value = values[i, j]
        if np.isfinite(value) and value != 0 and abs(value) >= threshold:
            graph.add_edge(
                int(matrix.index[i]), int(matrix.columns[j]),
                weight=float(abs(value)), correlation=float(value),
            )
    return graph


def graph_metrics(
    graph: nx.Graph,
) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Describe a connectivity graph as a whole and channel by channel.

    All of these change with the threshold and the number of channels, so
    compare only graphs built in the same way.
    """
    count = graph.number_of_nodes()
    parts = sorted(nx.connected_components(graph), key=len, reverse=True)
    largest = graph.subgraph(parts[0]) if parts else graph
    communities = (
        nx.community.louvain_communities(graph, weight="weight", seed=0)
        if graph.number_of_edges() else [{node} for node in graph]
    )
    community = {
        node: number for number, group in enumerate(communities)
        for node in group
    }
    clustering = nx.clustering(graph)
    between = nx.betweenness_centrality(graph)

    overall = {
        "channels": count,
        "connections": graph.number_of_edges(),
        "density": nx.density(graph) if count > 1 else float("nan"),
        "mean_degree": (
            2 * graph.number_of_edges() / count if count else float("nan")
        ),
        "mean_clustering": (
            float(np.mean(list(clustering.values()))) if count
            else float("nan")
        ),
        "largest_component": len(largest),
        "path_length_in_largest": (
            nx.average_shortest_path_length(largest)
            if len(largest) > 1 else float("nan")
        ),
        "communities": len(communities),
        "modularity": (
            nx.community.modularity(graph, communities, weight="weight")
            if graph.number_of_edges() else float("nan")
        ),
    }
    channels = pd.DataFrame([
        {
            "channel": node,
            "degree": graph.degree(node),
            "strength": graph.degree(node, weight="weight"),
            "clustering": clustering[node],
            "betweenness": between[node],
            "community": community[node],
        }
        for node in graph
    ], columns=[
        "channel", "degree", "strength", "clustering", "betweenness",
        "community",
    ])
    return overall, channels
