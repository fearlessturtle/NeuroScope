"""Three-dimensional views, the electrode map and live activity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from neuroscope.core import connectivity as links
from neuroscope.core.network_analysis import channel_activity_matrix
from neuroscope.core.pipeline import signal_part, working_channels
from neuroscope.core.recording import EEG, Recording
from neuroscope.core.signal_processing import robust_scale
from neuroscope.core.spike_analysis import firing_rate_by_channel
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    metrics,
    origin_banner,
    pick_time,
    section,
    table,
)
from neuroscope.ui.pages.network import connectivity_controls
from neuroscope.ui.scenes import scene, use_scenes
from neuroscope.visualization.electrode_map import (
    channel_activity_stats,
    create_channel_timeline,
    create_electrode_map,
)
from neuroscope.visualization.neural_3d import (
    animated_scene,
    channel_positions,
    electrode_scene,
    network_scene,
)
from neuroscope.visualization.scene_data import (
    activity_scene,
    array_scene,
    network_scene_data,
)

HELP = "Drag to turn, scroll to zoom, right-drag to move, double-click to " \
       "reset."
HELP_SCENE = "Drag to turn, right-drag to move, double-click to reset. " \
             "Click once, then scroll to zoom."


def render(recording: Recording) -> None:
    header(
        "3D Neural Visualization",
        "Activity and connectivity of the electrodes. Positions are those of "
        "electrodes, never of neurons.", recording,
    )
    names = ["Array", "Activity over time", "Network", "Electrode map",
             "Live"]
    tabs = st.tabs(names)
    for tab, show in zip(tabs, (_array, _movie, _network, _map, _live)):
        with tab, section():
            show(recording)


def _help() -> str:
    return HELP_SCENE if use_scenes() else HELP


def _spiking(recording: Recording) -> bool:
    return recording.has_spikes and recording.modality != EEG


def _amounts(recording: Recording) -> tuple[dict[int, float], str]:
    options = []
    if _spiking(recording):
        options.append("Firing rate (Hz)")
    if recording.has_signals:
        options += [f"RMS ({recording.units})", f"Spread ({recording.units})"]
    if not options:
        raise ValueError("The recording has neither spikes nor a signal.")
    chosen = st.selectbox("Height and colour", options)
    if chosen.startswith("Firing"):
        rates = firing_rate_by_channel(recording.spikes, recording.duration_s)
        return dict(zip(rates["channel"], rates["rate_hz"])), chosen

    def compute():
        part = signal_part(recording, 10.0)
        data = np.asarray(part.signals, float)
        if chosen.startswith("RMS"):
            return np.sqrt(np.nanmean(
                (data - np.nanmean(data, axis=0)) ** 2, axis=0
            ))
        return robust_scale(np.nan_to_num(data))[1]

    values = state.cached("amount", compute, chosen)
    if len(recording.signals) / recording.sampling_rate_hz > 10:
        st.caption("Measured over the first 10 s.")
    return dict(zip(recording.channel_ids, values)), chosen


def _array(recording: Recording) -> None:
    left, right = st.columns([1, 3])
    with left:
        amounts, label = _amounts(recording)
        selected = st.selectbox("Highlight channel",
                                ["None", *recording.channel_ids])
        selected = None if selected == "None" else selected
        show = st.toggle("Show connectivity")
        st.caption(_help())
        if use_scenes() and _spiking(recording):
            st.caption("Flashes replay the recorded spikes. The columns stay "
                       "at the chosen value.")
    graph = None
    if show:
        matrix, measure, threshold = connectivity_controls(recording, "array")
        graph = links.build_graph(matrix, threshold)
        if selected is not None and selected in graph:
            graph = graph.edge_subgraph(graph.edges(selected)).copy()
        count = graph.number_of_edges()
        st.caption(
            f"{count:,} links of {measure}, red positive and blue negative."
            + (" The 600 strongest are drawn." if count > 600 else "")
        )
    with right:
        shown = (recording, amounts, label, graph, selected)
        scene(array_scene(*shown, replay=_spiking(recording)), "scene_array",
              640, lambda: electrode_scene(*shown))
    if not channel_positions(recording)[1]:
        st.info("The source gives no electrode layout, so channels are placed "
                "on a square grid in order.")


def _movie(recording: Recording) -> None:
    start, end = pick_time(recording, "movie_time", 10.0)
    width = st.select_slider(
        "Time step (ms)", [20, 50, 100, 200, 500, 1000], 100
    ) / 1000
    part = recording.select(start_s=start, end_s=end)
    if _spiking(recording):
        activity = channel_activity_matrix(
            part.spikes, width, start, end - start
        ) / width
        label = "Firing rate (Hz)"
    elif recording.has_signals:
        size = max(1, int(width * recording.sampling_rate_hz))
        whole = len(part.signals) // size
        if whole < 2:
            raise ValueError("Choose a longer range or a shorter step.")
        data = np.asarray(part.signals[:whole * size], float)
        data = data - np.nanmedian(data, axis=0)
        values = np.sqrt(np.nanmean(
            data.reshape(whole, size, -1) ** 2, axis=1
        ))
        activity = pd.DataFrame(
            values, columns=part.channel_ids,
            index=part.signal_start_s + np.arange(whole) * size
            / recording.sampling_rate_hz,
        )
        label = f"RMS ({recording.units})"
    else:
        raise ValueError("The recording has neither spikes nor a signal.")
    if len(activity) > 120:
        st.caption(
            f"{len(activity):,} steps are averaged down to 120 frames or "
            "fewer. Choose a shorter range for finer steps."
        )
    shown = (part, activity, label, "Activity over time")
    scene(activity_scene(*shown), "scene_movie", 640,
          lambda: animated_scene(*shown))
    st.caption("Press Play or move the slider. " + _help())


def _network(recording: Recording) -> None:
    matrix, measure, threshold = connectivity_controls(recording, "space")
    graph = links.build_graph(matrix, threshold)
    if st.toggle("Hide channels without links", value=True):
        graph = graph.subgraph([n for n in graph if graph.degree(n)]).copy()
    metrics({
        "Channels shown": graph.number_of_nodes(),
        "Links": graph.number_of_edges(),
    }, 4)
    if graph.number_of_nodes() == 0:
        raise ValueError("No pair reaches the threshold. Lower it.")
    selected = st.selectbox("Highlight channel", ["None", *graph.nodes],
                            key="space_selected")
    shown = (
        graph, {n: float(graph.degree(n)) for n in graph}, "Links",
        None if selected == "None" else selected, f"Network by {measure}",
    )
    scene(network_scene_data(*shown), "scene_network", 640,
          lambda: network_scene(*shown))
    st.caption("Distance shows how strongly channels are linked, not where "
               "they are. " + _help())
    table(pd.DataFrame([
        {"first": a, "second": b, measure: d["correlation"]}
        for a, b, d in graph.edges(data=True)
    ]), "edges", "links")
    method_note("graphs")


def _map(recording: Recording) -> None:
    if not _spiking(recording):
        raise ValueError("The electrode map shows firing rates, so it needs "
                         "spikes.")
    if max(recording.channel_ids) > 63 or min(recording.channel_ids) < 0:
        raise ValueError("The map is made for arrays with channels 0 to 63.")
    start, end = pick_time(recording, "map_time")
    stats = channel_activity_stats(recording.spikes, start, end)
    key = f"map_channel_{st.session_state.active}"
    event = chart(create_electrode_map(stats), "scene_map",
                  on_select="rerun", selection_mode="points")
    points = (event or {}).get("selection", {}).get("points", [])
    clicked = points[0].get("text") if points else None
    if clicked and str(clicked).isdigit() and (
        st.session_state.get("last_click") != clicked
    ):
        st.session_state.last_click = clicked
        st.session_state[key] = int(clicked)
    channel = st.selectbox("Channel (or click the map)", range(64), key=key)
    chart(create_channel_timeline(
        recording.spikes, channel, start, end
    ), "map_timeline")
    table(stats, "map", "electrode activity")


@st.fragment(run_every=1.0)
def _live(recording: Recording) -> None:
    monitor = state.live_monitor()
    info = monitor.info
    if info is None or monitor.duration() <= 0:
        st.info("Nothing is being recorded. Start under Data Acquisition, and "
                "this view follows it every second.")
        return
    origin_banner(info.origin, info.source)
    window = st.select_slider("Rates over the latest (s)", [1, 2, 5, 10], 2)
    now, spikes = monitor.duration(), monitor.spikes
    recent = spikes[spikes["timestamp_s"] >= now - window]
    shell = Recording(
        name="Live", source=info.source, origin=info.origin,
        channel_ids=info.channel_ids, channel_metadata=info.channel_metadata,
    )
    if not spikes.empty:
        counts = recent["channel"].value_counts() / window
        amounts, label = counts.to_dict(), "Rate (Hz)"
    else:
        found = monitor.recent_signals(window)
        if found is None:
            return
        values = found[1] - np.nanmedian(found[1], axis=0)
        size = np.sqrt(np.nanmean(values ** 2, axis=0))
        amounts = dict(zip(info.channel_ids, size))
        label = f"RMS ({info.units})"
    shown = {"recording": shell, "values": amounts, "label": label,
             "title": f"{monitor.status}, {now:.1f} s"}
    scene(array_scene(**shown), "scene_live", 640,
          lambda: electrode_scene(**shown))
