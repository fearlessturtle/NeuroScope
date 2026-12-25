"""
What the 3D world shows, as plain data.

Columns, flashes, links, traces and spectra are results. The cells and the
surroundings are drawn by ``world.js`` and hold no measurement.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from neuroscope.core.connectivity import build_graph
from neuroscope.core.pipeline import AnalysisResult, working_channels
from neuroscope.core.recording import EEG, Recording
from neuroscope.core.teaching import Played
from neuroscope.visualization.scene_data import (
    array_scene,
    head_scene,
    network_scene_data,
)

TRACE_POINTS = 420


def spikes_only(recording: Recording) -> Recording:
    """The same spikes without the signal, which is faster to analyse."""
    if not recording.has_spikes or not recording.has_signals:
        return recording
    return replace(
        recording, signals=None, waveforms=[],
        stated_duration_s=recording.duration_s,
    )


def array_part(result: AnalysisResult) -> dict[str, Any]:
    """Electrodes with their firing rate, or the size of their signal."""
    recording = result.recording
    rates = result.tables.get("firing_rates")
    if rates is not None and not rates.empty:
        values = dict(zip(rates["channel"], rates["mean_rate_hz"]))
        label = "Firing rate (Hz)"
    else:
        quality = result.tables.get("channel_quality")
        values = {} if quality is None else dict(
            zip(quality["channel"], quality["rms"])
        )
        label = f"Signal size, RMS ({recording.units})"
    scene = array_scene(recording, values, label, replay=True)
    scene["cells"] = recording.modality != EEG
    counts = (
        recording.spikes["channel"].value_counts().to_dict()
        if recording.has_spikes else {}
    )
    for node in scene["nodes"]:
        node["spikes"] = int(counts.get(int(node["id"]), 0))
    return scene


def network_part(result: AnalysisResult) -> dict[str, Any] | None:
    matrix = result.tables.get("connectivity")
    if matrix is None or matrix.empty:
        return None
    graph = build_graph(matrix, result.settings.edge_threshold)
    return network_scene_data(
        graph, {n: float(graph.degree(n)) for n in graph}, "Links"
    )


def traces_part(recording: Recording, seconds: float = 2.0) -> dict[str, Any]:
    """The first seconds of up to eight channels, each scaled to its peak."""
    channels = working_channels(recording)[:8]
    columns = [list(recording.channel_ids).index(c) for c in channels]
    rate = recording.sampling_rate_hz
    signals = np.asarray(
        recording.signals[:int(seconds * rate), columns], dtype=float
    )
    signals = signals - np.nanmedian(signals, axis=0)
    # The largest value of each step, so that short spikes stay visible.
    size = max(1, int(np.ceil(len(signals) / TRACE_POINTS)))
    rows = len(signals) // size
    steps = np.nan_to_num(signals[:rows * size]).reshape(rows, size, -1)
    place = np.abs(steps).argmax(axis=1)
    values = np.take_along_axis(steps, place[:, None, :], axis=1)[:, 0, :]
    top = max(float(np.abs(values).max(initial=0)), 1e-12)
    return {
        "channels": [str(c) for c in channels], "seconds": rows * size / rate,
        "peak": top, "units": recording.units,
        "values": (values / top).round(3).T.tolist(),
    }


def lesson_part(played: Played) -> dict[str, Any]:
    """
    The double slit, judged by the first taught network before and after.

    Each trial: whether the path was watched, where the electrons landed, the
    answer of the network, and whether it was right.
    """
    return {
        when: [{"watched": f["game"][0], "landed": f["game"][1:],
                "move": f["move"], "outcome": f["outcome"]} for f in frames]
        for when, frames in played.replays.items()
    }


def study_part(
    found: dict[str, Any], places: dict[str, tuple[float, float]],
    marked: tuple[str, ...],
) -> dict[str, Any]:
    """The published result of the case study."""
    head = head_scene(found["electrode_db"], places, found["people"], marked)
    return {
        "people": found["people"], "nodes": head["nodes"],
        "maximum": head["maximum"],
        "frequencies": found["frequencies_hz"],
        "open": found["spectrum_open_db"],
        "closed": found["spectrum_closed_db"],
    }
