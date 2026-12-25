"""
Three-dimensional views of channel activity and connectivity.

Everything drawn comes from the analysis. Positions are those of the
electrodes where the layout is known. They are never positions of neurons.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from neuroscope.core.recording import Recording
from neuroscope.visualization.theme import (
    DIVERGING,
    GRID,
    SEQUENTIAL,
    SURFACE,
    TEXT,
    style,
)

MAX_DRAWN_EDGES = 600


def channel_positions(
    recording: Recording,
) -> tuple[dict[int, tuple[float, float]], bool]:
    """
    Grid row and column of each channel, and whether they are real.

    Without a stated layout, channels are put on a square grid in order.
    """
    table = recording.channel_metadata
    if table is not None and {"row", "col"} <= set(table.columns):
        known = {
            int(r.channel): (float(r.row), float(r.col))
            for r in table.itertuples()
            if pd.notna(r.row) and pd.notna(r.col)
        }
        if all(c in known for c in recording.channel_ids):
            return {c: known[c] for c in recording.channel_ids}, True
    side = max(1, int(np.ceil(np.sqrt(recording.channel_count))))
    return {
        channel: (float(n // side), float(n % side))
        for n, channel in enumerate(recording.channel_ids)
    }, False


def _scene(figure: go.Figure, title: str, height: int, z: str) -> go.Figure:
    style(figure, title, height=height)
    hidden = {"visible": False}
    figure.update_layout(
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
        showlegend=False,
        # Keeps the camera where the user left it when data updates.
        uirevision="keep",
        scene={
            "xaxis": hidden, "yaxis": hidden,
            "zaxis": {
                "title": z, "gridcolor": GRID, "backgroundcolor": SURFACE,
                "visible": bool(z), "color": TEXT,
            },
            "bgcolor": SURFACE,
            "aspectmode": "manual",
            "aspectratio": {"x": 1.2, "y": 1.2, "z": 0.6 if z else 1.0},
            "camera": {"eye": {"x": 1.25, "y": -1.45, "z": 0.95}},
        },
    )
    return figure


def _edge_traces(
    graph: nx.Graph, place: dict[int, tuple[float, float, float]]
) -> list[go.Scatter3d]:
    """Lines in five steps of strength, because a trace has one width."""
    edges = sorted(
        graph.edges(data=True), key=lambda e: e[2]["weight"], reverse=True
    )[:MAX_DRAWN_EDGES]
    if not edges:
        return []
    weights = np.array([e[2]["weight"] for e in edges])
    low, high = weights.min(), weights.max()
    levels = (
        np.zeros(len(edges), int) if high - low < 1e-9
        else np.minimum(4, ((weights - low) / (high - low) * 5).astype(int))
    )
    traces = []
    for sign, color in ((1, DIVERGING[-1][1]), (-1, DIVERGING[0][1])):
        for level in range(5):
            x, y, z = [], [], []
            for (a, b, data), step in zip(edges, levels):
                positive = data["correlation"] >= 0
                if step != level or positive != (sign > 0):
                    continue
                for axis, values in zip((x, y, z), zip(place[a], place[b])):
                    axis += [*values, None]
            if x:
                traces.append(go.Scatter3d(
                    x=x, y=y, z=z, mode="lines", hoverinfo="skip",
                    line={"color": color, "width": 1 + 1.2 * level},
                    opacity=0.25 + 0.15 * level,
                    name="Positive" if sign > 0 else "Negative",
                ))
    return traces


def electrode_scene(
    recording: Recording,
    values: dict[int, float],
    label: str,
    graph: nx.Graph | None = None,
    selected: int | None = None,
    maximum: float | None = None,
    title: str = "",
    height: int = 640,
) -> go.Figure:
    """
    Channels at their electrode positions. Height and colour show ``values``.

    ``graph`` adds connectivity as lines, red for positive and blue for
    negative values, thicker when stronger.
    """
    places, _ = channel_positions(recording)
    channels = list(recording.channel_ids)
    amount = np.array([values.get(c, 0.0) for c in channels], dtype=float)
    amount = np.nan_to_num(amount)
    top = maximum if maximum else max(float(amount.max()), 1e-9)
    point = {
        c: (places[c][1], -places[c][0], float(v))
        for c, v in zip(channels, amount)
    }

    figure = go.Figure()
    stems = {"x": [], "y": [], "z": []}
    for x, y, z in point.values():
        stems["x"] += [x, x, None]
        stems["y"] += [y, y, None]
        stems["z"] += [0, z, None]
    figure.add_trace(go.Scatter3d(
        **stems, mode="lines", hoverinfo="skip",
        line={"color": GRID, "width": 3},
    ))
    if graph is not None:
        figure.add_traces(_edge_traces(graph, point))
    figure.add_trace(go.Scatter3d(
        x=[point[c][0] for c in channels],
        y=[point[c][1] for c in channels],
        z=[point[c][2] for c in channels],
        mode="markers+text",
        text=[str(c) for c in channels],
        textfont={"size": 9, "color": TEXT},
        textposition="top center",
        customdata=amount,
        hovertemplate=(
            f"Channel %{{text}}<br>{label}: %{{customdata:.3g}}"
            "<extra></extra>"
        ),
        marker={
            "size": 9, "color": amount, "colorscale": SEQUENTIAL,
            "cmin": 0, "cmax": top, "showscale": True,
            "colorbar": {"title": label, "thickness": 14, "len": 0.7},
            "line": {"color": TEXT, "width": 0.5},
        },
    ))
    if selected in point:
        x, y, z = point[selected]
        figure.add_trace(go.Scatter3d(
            x=[x], y=[y], z=[z], mode="markers", hoverinfo="skip",
            marker={
                "size": 17, "color": "rgba(0,0,0,0)", "symbol": "circle-open",
                "line": {"color": "#E76624", "width": 4},
            },
        ))
    _scene(figure, title, height, label)
    figure.update_layout(scene_zaxis_range=[-0.05 * top, top * 1.1])
    return figure


def average_frames(
    recording: Recording, activity: pd.DataFrame, max_frames: int = 120
) -> tuple[np.ndarray, np.ndarray]:
    """Times and values (frames x channels), at most ``max_frames`` steps."""
    if activity.empty:
        raise ValueError("There is no activity to animate.")
    size = int(np.ceil(len(activity) / max_frames))
    group = np.arange(len(activity)) // size
    times = activity.index.to_numpy()[::size]
    data = activity.groupby(group).mean().reindex(
        columns=list(recording.channel_ids), fill_value=0.0
    )
    return times, data.to_numpy(float)


def animated_scene(
    recording: Recording,
    activity: pd.DataFrame,
    label: str,
    title: str = "",
    max_frames: int = 120,
) -> go.Figure:
    """
    Activity over time with a play button and a time slider.

    ``activity`` has a row for each time and a column for each channel. Long
    tables are averaged down to ``max_frames`` steps.
    """
    times, data = average_frames(recording, activity, max_frames)
    channels = list(recording.channel_ids)
    top = max(float(data.max()), 1e-9)

    figure = electrode_scene(
        recording, dict(zip(channels, data[0])), label,
        maximum=top, title=title,
    )
    figure.frames = [
        go.Frame(
            name=str(n),
            traces=[0, 1],
            data=[
                go.Scatter3d(z=np.column_stack([
                    np.zeros(len(row)), row, np.full(len(row), np.nan)
                ]).ravel()),
                go.Scatter3d(
                    z=row, customdata=row, marker={"color": row}
                ),
            ],
        )
        for n, row in enumerate(data)
    ]
    show = {"mode": "immediate", "transition": {"duration": 0}}
    figure.update_layout(
        margin={"b": 70},
        updatemenus=[{
            "type": "buttons", "direction": "left", "x": 0, "y": -0.02,
            "xanchor": "left", "yanchor": "top", "showactive": False,
            "bgcolor": GRID, "font": {"color": TEXT},
            "buttons": [
                {
                    "label": "Play", "method": "animate",
                    "args": [None, {
                        **show, "fromcurrent": True,
                        "frame": {"duration": 100, "redraw": True},
                    }],
                },
                {
                    "label": "Pause", "method": "animate",
                    "args": [[None], {
                        **show, "frame": {"duration": 0, "redraw": False},
                    }],
                },
            ],
        }],
        sliders=[{
            "x": 0.16, "len": 0.8, "y": -0.02, "yanchor": "top",
            "currentvalue": {"prefix": "Time: ", "suffix": " s"},
            "steps": [
                {
                    "label": f"{t:.2f}", "method": "animate",
                    "args": [[str(n)], {
                        **show, "frame": {"duration": 0, "redraw": True},
                    }],
                }
                for n, t in enumerate(times)
            ],
        }],
    )
    return figure


def network_scene(
    graph: nx.Graph,
    values: dict[int, float] | None = None,
    label: str = "Connections",
    selected: int | None = None,
    title: str = "",
    height: int = 640,
) -> go.Figure:
    """
    The connectivity graph, with strongly linked channels drawn together.

    Positions show the structure of the graph, not places on the array.
    """
    if graph.number_of_nodes() == 0:
        raise ValueError("There are no channels to draw.")
    if values is None:
        values = {n: float(graph.degree(n)) for n in graph}
    layout = nx.spring_layout(graph, dim=3, seed=42, weight="weight")
    place = {n: tuple(float(v) for v in layout[n]) for n in graph}
    amount = np.array([values.get(n, 0.0) for n in graph], dtype=float)
    top = max(float(np.nanmax(amount)), 1e-9)

    figure = go.Figure(_edge_traces(graph, place))
    figure.add_trace(go.Scatter3d(
        x=[place[n][0] for n in graph],
        y=[place[n][1] for n in graph],
        z=[place[n][2] for n in graph],
        mode="markers+text",
        text=[str(n) for n in graph],
        textfont={"size": 10, "color": TEXT},
        textposition="top center",
        customdata=amount,
        hovertemplate=(
            f"Channel %{{text}}<br>{label}: %{{customdata:.3g}}"
            "<extra></extra>"
        ),
        marker={
            "size": 7 + 11 * np.sqrt(np.clip(amount, 0, None) / top),
            "color": amount, "colorscale": SEQUENTIAL, "cmin": 0,
            "cmax": top, "showscale": True, "opacity": 0.95,
            "colorbar": {"title": label, "thickness": 14, "len": 0.7},
            "line": {
                "width": 1,
                "color": TEXT,
            },
        },
        name="Channels",
    ))
    if selected in place:
        x, y, z = place[selected]
        figure.add_trace(go.Scatter3d(
            x=[x], y=[y], z=[z], mode="markers", hoverinfo="skip",
            marker={
                "size": 22, "color": "rgba(0,0,0,0)", "symbol": "circle-open",
                "line": {"color": "#E76624", "width": 4},
            },
        ))
    return _scene(figure, title, height, "")


def create_neural_network(
    spikes: pd.DataFrame,
    correlation_matrix: pd.DataFrame,
    threshold: float = 0.15,
) -> tuple[go.Figure, nx.Graph]:
    """3D correlation graph of the active channels, as in NeuroScope 4.0."""
    counts = spikes["channel"].value_counts()
    graph = nx.Graph()
    for channel in sorted(counts.index):
        graph.add_node(int(channel), spike_count=int(counts[channel]))
    ids = list(correlation_matrix.index)
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            value = correlation_matrix.loc[first, second]
            if (
                pd.notna(value) and abs(value) >= threshold and value != 0
                and first in graph and second in graph
            ):
                graph.add_edge(
                    int(first), int(second), weight=abs(float(value)),
                    correlation=float(value),
                )
    figure = network_scene(
        graph, {n: float(counts[n]) for n in graph}, "Spike count",
        title="3D correlation network",
    )
    return figure, graph
