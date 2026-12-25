"""Activity, connectivity, network bursts and population patterns."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from neuroscope.core import connectivity as links
from neuroscope.core import dynamics
from neuroscope.core.network_analysis import (
    channel_activity_matrix,
    detect_rate_anomalies,
    network_burst_summary,
)
from neuroscope.core.pipeline import (
    SIGNAL_MEASURES,
    SPIKE_MEASURES,
    network_bursts,
    signal_connectivity,
    signal_part,
    spike_connectivity,
    working_channels,
)
from neuroscope.core.propagation import burst_participation
from neuroscope.core.recording import EEG, Recording
from neuroscope.core.signal_processing import downsample
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    metrics,
    need_signal,
    number,
    section,
    table,
)
from neuroscope.ui.scenes import scene
from neuroscope.visualization import embedding
from neuroscope.visualization import signal_visualization as sv
from neuroscope.visualization.neural_3d import network_scene
from neuroscope.visualization.scene_data import network_scene_data

NOTES = {
    "STTC": "sttc", "Pearson": "correlation", "Spearman": "correlation",
    "wPLI": "wpli", "Coherence": "coherence", "PLV": "plv",
}


def connectivity_controls(
    recording: Recording, key: str
) -> tuple[pd.DataFrame, str, float]:
    """Choose a measure and return its matrix, name and threshold."""
    settings = state.settings()
    basis = []
    if recording.has_spikes and recording.modality != EEG:
        basis.append("Spikes")
    if recording.has_signals:
        basis.append("Signal")
    if not basis:
        raise ValueError("The recording has neither spikes nor a signal.")
    a, b, c, d = st.columns(4)
    kind = a.radio("Based on", basis, horizontal=True, key=f"{key}_basis")
    channels = working_channels(recording)
    if kind == "Spikes":
        measure = b.selectbox(
            "Measure", SPIKE_MEASURES,
            SPIKE_MEASURES.index(settings.spike_measure), key=f"{key}_spikes",
        )
        if measure == "STTC":
            window = c.slider("Window (ms)", 5.0, 200.0,
                              settings.sttc_window_ms, 5.0,
                              key=f"{key}_window")
            chosen = replace(settings, sttc_window_ms=window)
        else:
            width = c.slider("Bin width (ms)", 10, 1000,
                             int(settings.bin_width_s * 1000), 10,
                             key=f"{key}_bin")
            chosen = replace(settings, bin_width_s=width / 1000)
        matrix = state.cached(
            "spike_links",
            lambda: spike_connectivity(recording, channels, chosen, measure),
            measure, chosen,
        )
    else:
        need_signal(recording)
        measure = b.selectbox(
            "Measure", SIGNAL_MEASURES,
            SIGNAL_MEASURES.index(settings.signal_measure),
            key=f"{key}_signal",
        )
        bands = {
            name: edges
            for name, edges in settings.bands_of(recording.modality).items()
            if edges[1] < recording.sampling_rate_hz / 2
        }
        if not bands:
            raise ValueError("The sampling rate is too low for every band.")
        names = list(bands)
        band = c.selectbox("Band", names,
                           names.index("Alpha") if "Alpha" in names else 0,
                           key=f"{key}_band", disabled=measure == "Pearson")
        chosen = replace(settings, signal_band_hz=bands[band])
        matrix = state.cached(
            "signal_links",
            lambda: signal_connectivity(recording, channels, chosen, measure),
            measure, chosen,
        )
        if recording.modality == EEG and recording.duration_s < 100:
            st.warning(
                "EEG networks from less than about 100 s vary a lot. This "
                f"recording has {recording.duration_s:.0f} s."
            )
    threshold = d.slider("Link threshold", 0.0, 1.0, settings.edge_threshold,
                         0.05, key=f"{key}_threshold")
    return matrix, measure, threshold


def render(recording: Recording) -> None:
    header(
        "Neural Network Analysis",
        "How channels are active together. These are statistical "
        "associations, not physical connections or causes.", recording,
    )
    activity, connect, burst, lag, population = st.tabs([
        "Activity", "Connectivity", "Network bursts", "Cross-correlation",
        "Population patterns",
    ])
    with activity, section():
        _activity(recording)
    with connect, section():
        _connectivity(recording)
    with burst, section():
        _bursts(recording)
    with lag, section():
        _lags(recording)
    with population, section():
        _population(recording)


def _need_spikes(recording: Recording) -> None:
    if recording.modality == EEG:
        raise ValueError("This analysis needs spikes, which EEG does not "
                         "show.")
    if not recording.has_spikes:
        raise ValueError("This analysis needs spikes. Detect them under Spike "
                         "Analysis first.")


def _counts(recording: Recording, width: float) -> pd.DataFrame:
    return state.cached("counts", lambda: channel_activity_matrix(
        recording.spikes, width, recording.start_s,
        None if recording.duration_is_estimated else recording.duration_s,
    ).reindex(columns=working_channels(recording), fill_value=0), width)


def _activity(recording: Recording) -> None:
    _need_spikes(recording)
    width = st.slider("Bin width (ms)", 10, 2000,
                      int(state.settings().bin_width_s * 1000), 10) / 1000
    counts = _counts(recording, width)
    chart(sv.activity_heatmap(
        counts / width, "Firing rate over time", "Rate (Hz)"
    ), "activity_matrix")
    chart(sv.line(
        counts.index.to_numpy(), counts.sum(axis=1).to_numpy() / width,
        "Population firing rate", "Time (s)", "Spikes per second",
    ), "population_rate")
    with section("Unusual one-second windows"):
        limit = st.slider("Threshold (SD from the mean)", 1.0, 6.0, 2.5, 0.5)
        table(detect_rate_anomalies(
            recording.spikes, 1.0, limit, recording.start_s,
            None if recording.duration_is_estimated else recording.duration_s,
        ), "rate_anomalies", "rate anomalies")
        method_note("unusual")


def _connectivity(recording: Recording) -> None:
    matrix, measure, threshold = connectivity_controls(recording, "network")
    graph = links.build_graph(matrix, threshold)
    overall, nodes = links.graph_metrics(graph)
    metrics({
        f"Synchronization index (mean {measure})": links.mean_connectivity(
            matrix
        ),
        "Links": overall["connections"],
        "Density": overall["density"],
        "Mean clustering": overall["mean_clustering"],
    })
    left, right = st.columns(2)
    with left:
        chart(sv.matrix(
            matrix, f"{measure} between channels", measure,
            signed=measure not in ("Coherence", "PLV"),
        ), "connectivity_matrix")
    with right:
        shown = {
            "graph": graph,
            "values": dict(zip(nodes["channel"], nodes["strength"])),
            "label": "Strength",
            "title": "Strongly linked channels lie together",
        }
        scene(network_scene_data(**shown), "connectivity_graph", 520,
              lambda: network_scene(**shown, height=520))
    if measure in ("Pearson", "Spearman") and recording.has_spikes and (
        st.checkbox("Estimate the level that unrelated channels reach")
    ):
        counts = _counts(recording, state.settings().bin_width_s)
        level = state.cached("shuffle", lambda: links.shuffle_threshold(
            counts[matrix.index].to_numpy(float), list(matrix.index),
            measure.lower(),
        ), measure, state.settings().bin_width_s)
        st.info(
            f"With shifted times, 95% of pairs stay below {level:.3f} at the "
            "bin width from Settings."
        )
    table(nodes, "nodes", "channels in the graph")
    with st.expander("All graph measures"):
        st.dataframe(pd.DataFrame({
            "measure": [k.replace("_", " ") for k in overall],
            "value": [number(v) for v in overall.values()],
        }), hide_index=True)
    with st.expander("Matrix"):
        table(matrix, "matrix", f"{measure} matrix")
    method_note(NOTES[measure], "graphs")


def _bursts(recording: Recording) -> None:
    _need_spikes(recording)
    settings = state.settings()
    a, b, c = st.columns(3)
    window = a.number_input("Window for the spikes (ms), 0 for automatic",
                            0.0, 5000.0, settings.network_burst_window_ms or 0.0)
    spikes = b.slider("Fewest spikes", 3, 100,
                      settings.network_burst_min_spikes)
    channels = c.slider("Fewest channels", 2, 64,
                        settings.network_burst_min_channels)
    chosen = replace(
        settings, network_burst_window_ms=window or None,
        network_burst_min_spikes=spikes, network_burst_min_channels=channels,
    )
    bursts = state.cached(
        "network_bursts", lambda: network_bursts(recording.spikes, chosen),
        chosen,
    )
    summary = network_burst_summary(
        recording.spikes, bursts, recording.duration_s
    )
    metrics({
        "Network bursts": summary["burst_count"],
        "Per minute": summary["bursts_per_minute"],
        "Mean duration": number(summary["mean_duration_ms"], "ms"),
        "Mean interval": number(summary["mean_interval_s"], "s"),
        "Interval CV": summary["cv_interval"],
        "Spikes in bursts": f"{summary['spikes_in_bursts_percent']:.0f} %",
    }, 3)
    chart(sv.raster(recording.spikes, bursts, "Spikes and network bursts"),
          "network_raster")
    if bursts.empty:
        st.info("No network bursts were identified.")
    else:
        table(bursts, "network_bursts", "network bursts")
        with section("Who takes part, and who starts"):
            part = burst_participation(
                recording.spikes, bursts, working_channels(recording)
            )
            left, right = st.columns(2)
            with left:
                chart(sv.bars(part, "channel", "joined_percent",
                              "Share of bursts joined", "Channel", "%"),
                      "burst_joined")
            with right:
                chart(sv.bars(part, "channel", "median_delay_ms",
                              "Median delay after burst start", "Channel",
                              "ms"), "burst_delay")
            table(part, "participation", "burst participation")
            method_note("propagation")
    method_note("network_bursts")


def _lags(recording: Recording) -> None:
    channels = working_channels(recording)
    if len(channels) < 2:
        raise ValueError("At least 2 channels are needed.")
    a, b, c = st.columns(3)
    first = a.selectbox("First channel", channels, 0)
    second = b.selectbox("Second channel", channels, 1)
    use_spikes = recording.has_spikes and recording.modality != EEG
    if use_spikes:
        width = c.slider("Bin width (ms)", 1, 100, 10, key="lag_bin") / 1000
        longest = 0.5
        counts = _counts(recording, width)
        x, y = (counts[k].to_numpy(float) for k in (first, second))
        rate = 1 / width
    else:
        need_signal(recording)
        longest = c.slider("Longest lag (ms)", 10, 1000, 200) / 1000
        part = signal_part(recording, state.settings().max_signal_s)
        x, y = part.channel_signal(first), part.channel_signal(second)
        rate = part.sampling_rate_hz
        if rate > 2_000:
            joined, rate = downsample(np.column_stack([x, y]), rate, 1_000)
            x, y = joined.T
    if first == second:
        raise ValueError("Choose two different channels.")
    if x.std() == 0 or y.std() == 0:
        raise ValueError("One of the channels does not change.")
    lags, values = links.cross_correlation(x, y, int(longest * rate))
    peak = int(np.nanargmax(np.abs(values)))
    metrics({
        "Strongest correlation": float(values[peak]),
        "At lag": f"{1000 * lags[peak] / rate:.1f} ms",
    }, 3)
    figure = sv.line(
        1000 * lags / rate, values,
        f"Channels {first} and {second}", "Lag (ms)", "Correlation", 340,
    )
    chart(figure, "cross_correlation")
    st.caption(
        f"A positive lag means that channel {second} follows channel {first}."
    )
    method_note("correlation")


def _population(recording: Recording) -> None:
    channels = working_channels(recording)
    if recording.has_spikes and recording.modality != EEG:
        a, b, c = st.columns(3)
        width = a.slider("Bin width (ms)", 20, 2000, 100, 20,
                         key="pca_bin") / 1000
        least = c.slider("Leave out channels below (Hz)", 0.0, 5.0, 0.5)
        counts = _counts(recording, width)
        kept = [
            c for c in counts.columns
            if counts[c].sum() / max(recording.duration_s, 1e-9) >= least
        ]
        data, times = counts[kept].to_numpy(float), counts.index.to_numpy()
        note = "spike counts"
    else:
        need_signal(recording)
        a, b, c = st.columns(3)
        width = a.slider("Window (ms)", 100, 5000, 500, 100,
                         key="pca_window") / 1000
        part = signal_part(recording, state.settings().max_signal_s)
        size = int(width * part.sampling_rate_hz)
        whole = len(part.signals) // size
        if whole < 10:
            raise ValueError("The recording is too short for this window.")
        kept = channels
        blocks = np.asarray(
            part.select(channels).signals[:whole * size], float
        ).reshape(whole, size, -1)
        data = np.log(blocks.std(axis=1) + 1e-9)
        times = part.signal_start_s + np.arange(whole) * width
        note = "log amplitude per window"
    groups = b.selectbox("Clusters", ["Automatic", *range(2, 9)])
    if len(kept) < 2:
        raise ValueError("Fewer than 2 channels are active enough.")
    parts = state.cached("pca", lambda: dynamics.principal_components(
        data, kept, min(3, len(kept))
    ), width, kept)
    labels, tried = state.cached("clusters", lambda: dynamics.cluster_activity(
        parts.scores, None if groups == "Automatic" else groups
    ), width, kept, groups)
    best = float(tried["silhouette"].max())
    metrics({
        "Channels used": len(kept),
        "Effective dimension": parts.effective_dimension,
        "First 3 components": f"{100 * parts.explained[:3].sum():.0f} %",
        "Silhouette": best,
    })
    if best < 0.25:
        st.info("The silhouette is below 0.25, so there is no clear grouping.")
    chart(embedding.component_scatter(parts.scores, times, labels),
          "pca_scatter")
    st.caption(f"Based on {note}. Each point is one time window.")
    left, right = st.columns(2)
    with left:
        chart(embedding.explained_variance(parts.explained), "pca_variance")
    with right:
        chart(embedding.loadings(parts.loadings), "pca_loadings")
    with section("Unusual periods"):
        threshold = st.slider("Threshold (robust SD)", 2.0, 20.0, 5.0,
                              key="unusual_threshold")
        table(dynamics.unusual_periods(data, kept, times, threshold),
              "unusual", "unusual periods")
        method_note("unusual")
    method_note("pca", "clusters")
