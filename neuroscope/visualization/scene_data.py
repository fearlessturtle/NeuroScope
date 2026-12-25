"""
What the three.js scenes show, as plain data.

The scenes are drawn in the browser by ``neuroscope/ui/scenes``. They hold the
same values as the Plotly views in ``neural_3d``, and nothing that was not
measured or calculated: heights and colours are results, lines are links
above the threshold, and flashes are single spikes at their recorded times.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from neuroscope.core.experiment import ExperimentPlan
from neuroscope.core.recording import Recording
from neuroscope.visualization.neural_3d import (
    MAX_DRAWN_EDGES,
    average_frames,
    channel_positions,
)

MAX_REPLAY_SPIKES = 12_000


def _links(graph: nx.Graph | None, order: dict[int, int]) -> list[list[int]]:
    """First and second node, strength from 0 to 4, and sign."""
    if graph is None:
        return []
    edges = sorted(
        graph.edges(data=True), key=lambda e: e[2]["weight"], reverse=True
    )[:MAX_DRAWN_EDGES]
    edges = [e for e in edges if e[0] in order and e[1] in order]
    if not edges:
        return []
    weights = np.array([e[2]["weight"] for e in edges], dtype=float)
    spread = weights.max() - weights.min()
    levels = (
        np.zeros(len(edges), int) if spread < 1e-9
        else np.minimum(4, (weights - weights.min()) / spread * 5).astype(int)
    )
    return [
        [order[a], order[b], int(level), 1 if d["correlation"] >= 0 else -1]
        for (a, b, d), level in zip(edges, levels)
    ]


def _amounts(channels: list[int], values: dict[int, float]) -> list[float]:
    found = np.array([values.get(c, 0.0) for c in channels], dtype=float)
    return np.nan_to_num(found).tolist()


def spike_replay(
    recording: Recording, channels: list[int],
    start_s: float | None = None, length_s: float = 20.0,
    pulses: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """The recorded spikes of a stretch, shortened when there are too many."""
    if not recording.has_spikes:
        return None
    order = {c: n for n, c in enumerate(channels)}
    spikes = recording.spikes.sort_values("timestamp_s", kind="stable")
    spikes = spikes[spikes["channel"].isin(order)]
    if start_s is None:
        start_s = min(recording.start_s, float(spikes["timestamp_s"].min())) \
            if len(spikes) else recording.start_s
    end = min(start_s + length_s, max(
        recording.start_s + recording.duration_s, start_s + 0.1
    ))
    spikes = spikes[spikes["timestamp_s"].between(start_s, end)]
    if spikes.empty:
        return None
    if len(spikes) > MAX_REPLAY_SPIKES:
        spikes = spikes.iloc[:MAX_REPLAY_SPIKES]
        end = float(spikes["timestamp_s"].iloc[-1])
    times = np.empty(0) if pulses is None else np.asarray(pulses, float)
    return {
        "start": float(start_s), "end": float(end),
        "spikes": [
            [round(float(t), 4), order[int(c)]] for t, c in
            zip(spikes["timestamp_s"], spikes["channel"])
        ],
        "pulses": [round(float(t), 4) for t in times
                   if start_s <= t <= end],
    }


def array_scene(
    recording: Recording, values: dict[int, float], label: str,
    graph: nx.Graph | None = None, selected: int | None = None,
    maximum: float | None = None, title: str = "", replay: bool = False,
) -> dict[str, Any]:
    """Channels at their electrode positions, as ``electrode_scene``."""
    channels = list(recording.channel_ids)
    places, _ = channel_positions(recording)
    amounts = _amounts(channels, values)
    order = {c: n for n, c in enumerate(channels)}
    return {
        "mode": "array", "title": title, "label": label,
        "maximum": float(maximum or max(max(amounts, default=0), 1e-9)),
        "nodes": [
            {"id": str(c), "x": float(places[c][1]),
             "y": -float(places[c][0]), "z": 0.0, "v": v}
            for c, v in zip(channels, amounts)
        ],
        "links": _links(graph, order), "selected": order.get(selected),
        "replay": spike_replay(recording, channels) if replay else None,
    }


def activity_scene(
    recording: Recording, activity: pd.DataFrame, label: str,
    title: str = "",
) -> dict[str, Any]:
    """Activity over time in the same frames as ``animated_scene``."""
    times, data = average_frames(recording, activity)
    top = max(float(np.nanmax(data)), 1e-9)
    channels = list(recording.channel_ids)
    scene = array_scene(
        recording, dict(zip(channels, data[0])), label, maximum=top,
        title=title,
    )
    scene["frames"] = {
        "times": [float(t) for t in times],
        "values": np.nan_to_num(data).round(5).tolist(),
    }
    return scene


def network_scene_data(
    graph: nx.Graph, values: dict[int, float], label: str,
    selected: int | None = None, title: str = "",
) -> dict[str, Any]:
    """The graph in the same layout as ``network_scene``."""
    if graph.number_of_nodes() == 0:
        raise ValueError("There are no channels to draw.")
    layout = nx.spring_layout(graph, dim=3, seed=42, weight="weight")
    nodes = list(graph)
    order = {n: i for i, n in enumerate(nodes)}
    amounts = _amounts(nodes, values)
    return {
        "mode": "network", "title": title, "label": label,
        "maximum": max(max(amounts), 1e-9),
        "nodes": [
            {"id": str(n), **dict(zip("xyz", map(float, layout[n]))), "v": v}
            for n, v in zip(nodes, amounts)
        ],
        "links": _links(graph, order), "selected": order.get(selected),
        "rotate": True,
    }


def head_scene(
    values: dict[str, float], places: dict[str, tuple[float, float]],
    people: int, marked: tuple[str, ...],
) -> dict[str, Any]:
    """The opening scene: the measured result of the case study."""
    return {
        "mode": "head", "label": "Alpha rise (dB)",
        "maximum": max(values.values()),
        "nodes": [
            {"id": name, "x": float(places[name][0]),
             "y": float(places[name][1]), "z": 0.0, "v": float(v),
             **({"mark": "measured"} if name in marked else {})}
            for name, v in values.items()
        ],
        "rotate": True,
        "hero": {
            "title": "See what the electrodes picked up.",
            "text": f"This is a real result. When {people} people closed "
                    "their eyes, alpha waves grew stronger, most of all at "
                    "the back of the head. Each beam is one electrode.",
            "low": "Eyes open", "high": "Eyes closed",
        },
    }


def experiment_scene(
    plan: ExperimentPlan, recording: Recording, change: pd.DataFrame,
    pulses: np.ndarray,
) -> dict[str, Any]:
    """Spikes and pulses of the stimulation phase, on the array."""
    channels = [int(c) for c in change["channel"]]
    rates = dict(zip(channels, change["stimulation_hz"]))
    part = recording.select(channels)
    scene = array_scene(part, rates, "Rate (Hz)",
                        title="Replay of the closed loop")
    for node in scene["nodes"]:
        if int(node["id"]) in plan.trigger_channels:
            node["mark"] = "trigger"
        elif int(node["id"]) in plan.stimulate_channels:
            node["mark"] = "stimulated"
    first, last = plan.phases()["stimulation"]
    scene["replay"] = spike_replay(
        part, channels, first, min(20.0, last - first), pulses
    )
    return scene
