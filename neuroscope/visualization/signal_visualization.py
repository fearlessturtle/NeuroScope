"""Charts of signals, spikes and channel measures over time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from neuroscope.visualization.theme import (
    ACCENT,
    DIVERGING,
    MUTED,
    SEQUENTIAL,
    SERIES,
    STATUS,
    STATUS_ICON,
    TEXT,
    color_for,
    style,
)

MAX_POINTS = 4_000


def thin(
    times: np.ndarray, values: np.ndarray, points: int = MAX_POINTS
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reduce a trace for drawing without losing its peaks.

    Keeps the smallest and largest sample of every stretch. Taking every
    n-th sample would hide spikes.
    """
    if len(values) <= points:
        return times, values
    size = int(np.ceil(len(values) / (points // 2)))
    whole = len(values) // size * size
    blocks = values[:whole].reshape(-1, size)
    if not np.isfinite(blocks).all():
        low = np.where(np.isfinite(blocks), blocks, np.inf).argmin(axis=1)
        high = np.where(np.isfinite(blocks), blocks, -np.inf).argmax(axis=1)
    else:
        low, high = blocks.argmin(axis=1), blocks.argmax(axis=1)
    index = np.sort(np.column_stack([low, high]), axis=1)
    index = (index + np.arange(len(blocks))[:, None] * size).ravel()
    index = np.concatenate([index, np.arange(whole, len(values))])
    return times[index], values[index]


def traces(
    times: np.ndarray,
    signals: np.ndarray,
    channel_ids: list[int],
    units: str,
    title: str = "Signal by channel",
    mask: np.ndarray | None = None,
) -> go.Figure:
    """Stacked traces on one scale, with artifacts marked."""
    finite = signals[np.isfinite(signals)]
    step = 1.0
    if len(finite):
        low, high = np.percentile(finite[:: max(1, len(finite) // 200_000)],
                                  [0.1, 99.9])
        step = max(float(high - low) * 1.2, 1e-9)
    figure = go.Figure()
    for row, channel in enumerate(channel_ids):
        base = -row * step
        x, y = thin(times, signals[:, row])
        figure.add_trace(go.Scattergl(
            x=x, y=y + base, customdata=y, mode="lines",
            line={"width": 1, "color": ACCENT},
            name=f"Channel {channel}", showlegend=False,
            hovertemplate=(
                f"Channel {channel}<br>%{{x:.4f}} s<br>"
                f"%{{customdata:.3g}} {units}<extra></extra>"
            ),
        ))
        if mask is not None and mask[:, row].any():
            marked = np.where(mask[:, row], signals[:, row], np.nan)
            index = np.flatnonzero(mask[:, row])
            index = index[:: max(1, len(index) // 1_000)]
            figure.add_trace(go.Scattergl(
                x=times[index], y=marked[index] + base, mode="markers",
                marker={"size": 4, "color": STATUS["Poor"]},
                name="Artifact", showlegend=False,
                hovertemplate="Artifact, %{x:.4f} s<extra></extra>",
            ))
    style(figure, title, "Time (s)", "", max(300, 60 + 46 * len(channel_ids)))
    figure.update_yaxes(
        tickvals=[-r * step for r in range(len(channel_ids))],
        ticktext=[str(c) for c in channel_ids],
        title_text=f"Channel (spacing {step:.3g} {units})",
    )
    return figure


def before_after(
    times: np.ndarray, before: np.ndarray, after: np.ndarray,
    channel: int, units: str, after_units: str | None = None,
) -> tuple[go.Figure, go.Figure]:
    """The same channel before and after processing, as two charts."""
    result = []
    for values, label, unit in (
        (before, "original", units), (after, "processed", after_units or units)
    ):
        x, y = thin(times, values)
        figure = go.Figure(go.Scattergl(
            x=x, y=y, mode="lines", line={"width": 1, "color": ACCENT},
            hovertemplate=f"%{{x:.4f}} s<br>%{{y:.3g}} {unit}<extra></extra>",
        ))
        result.append(style(
            figure, f"Channel {channel}, {label}", "Time (s)", unit, 260
        ))
    return result[0], result[1]


def raster(
    spikes: pd.DataFrame, bursts: pd.DataFrame | None = None,
    title: str = "Spike raster", limit: int = 100_000,
) -> go.Figure:
    """One mark per spike, with network bursts shaded."""
    shown = spikes
    if len(spikes) > limit:
        shown = spikes.sample(limit, random_state=0)
        title += f" ({limit:,} of {len(spikes):,} spikes)"
    figure = go.Figure(go.Scattergl(
        x=shown["timestamp_s"], y=shown["channel"], mode="markers",
        marker={"symbol": "line-ns-open", "size": 6, "color": ACCENT},
        hovertemplate="Channel %{y}<br>%{x:.4f} s<extra></extra>",
    ))
    if bursts is not None:
        figure.update_layout(shapes=[
            {
                "type": "rect", "xref": "x", "yref": "paper", "y0": 0,
                "y1": 1, "x0": b.start_s, "x1": b.end_s, "line_width": 0,
                "fillcolor": SERIES[1], "opacity": 0.22, "layer": "below",
            }
            for b in bursts.head(500).itertuples()
        ])
    return style(figure, title, "Time (s)", "Channel", 430)


def line(
    x: np.ndarray, y: np.ndarray, title: str, x_label: str, y_label: str,
    height: int = 280,
) -> go.Figure:
    figure = go.Figure(go.Scatter(
        x=x, y=y, mode="lines", line={"width": 2, "color": ACCENT},
        hovertemplate="%{x:.4g}<br>%{y:.4g}<extra></extra>",
    ))
    return style(figure, title, x_label, y_label, height)


def bars(
    table: pd.DataFrame, x: str, y: str, title: str, x_label: str,
    y_label: str, height: int = 300,
) -> go.Figure:
    figure = go.Figure(go.Bar(
        x=table[x].astype(str), y=table[y], marker_color=ACCENT,
        hovertemplate=f"{x_label} %{{x}}<br>%{{y:.4g}}<extra></extra>",
    ))
    style(figure, title, x_label, y_label, height)
    figure.update_layout(bargap=0.15)
    figure.update_xaxes(type="category", nticks=32)
    return figure


def histogram(
    values: np.ndarray, title: str, x_label: str, log: bool = False
) -> go.Figure:
    """Counts per bin. With ``log``, bins are even on a log scale."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & ((values > 0) | (not log))]
    if log and len(values):
        low, high = np.log10(values.min()), np.log10(values.max())
        edges = np.logspace(low, max(high, low + 0.1), 50)
        centres = np.sqrt(edges[:-1] * edges[1:])
    else:
        edges = np.histogram_bin_edges(values, bins=50)
        centres = (edges[:-1] + edges[1:]) / 2
    counts = np.histogram(values, edges)[0]
    figure = go.Figure(go.Bar(
        x=centres, y=counts, width=np.diff(edges) * 0.94,
        marker_color=ACCENT,
        hovertemplate="%{x:.4g}<br>%{y} counts<extra></extra>",
    ))
    style(figure, title, x_label, "Count", 300)
    if log:
        figure.update_xaxes(type="log")
    return figure


def activity_heatmap(
    activity: pd.DataFrame, title: str, value: str
) -> go.Figure:
    """Channels against time. Wide tables are averaged for drawing."""
    if len(activity) > 1_500:
        group = np.arange(len(activity)) // int(np.ceil(len(activity) / 1_500))
        times = activity.index.to_numpy()
        first = np.flatnonzero(np.diff(np.concatenate([[-1], group])))
        activity = activity.groupby(group).mean()
        activity.index = times[first]
    figure = go.Figure(go.Heatmap(
        x=activity.index, y=[str(c) for c in activity.columns],
        z=activity.to_numpy().T, colorscale=SEQUENTIAL,
        colorbar={"title": value},
        hovertemplate=(
            "Channel %{y}<br>%{x:.2f} s<br>%{z:.3g}<extra></extra>"
        ),
    ))
    style(figure, title, "Time (s)", "Channel", 430)
    figure.update_yaxes(type="category", nticks=16)
    return figure


def matrix(
    table: pd.DataFrame, title: str, value: str, signed: bool,
    limit: float | None = 1.0,
) -> go.Figure:
    """Channel by channel matrix. The diagonal is left blank."""
    values = table.to_numpy(dtype=float).copy()
    np.fill_diagonal(values, np.nan)
    if limit is None:
        finite = np.abs(values[np.isfinite(values)])
        limit = float(finite.max()) if len(finite) and finite.max() else 1.0
    labels = [str(c) for c in table.index]
    figure = go.Figure(go.Heatmap(
        z=values, x=labels, y=labels,
        colorscale=DIVERGING if signed else SEQUENTIAL,
        zmin=-limit if signed else 0, zmax=limit,
        colorbar={"title": value},
        hovertemplate=(
            "Channels %{y} and %{x}<br>%{z:.3f}<extra></extra>"
        ),
    ))
    style(figure, title, "Channel", "Channel", 520)
    figure.update_xaxes(type="category", nticks=16)
    figure.update_yaxes(type="category", nticks=16, autorange="reversed")
    return figure


def quality_grid(
    table: pd.DataFrame, positions: dict[int, tuple[int, int]]
) -> go.Figure:
    """Verdict of every channel at its place on the array."""
    figure = go.Figure()
    for verdict, color in STATUS.items():
        part = table[table["quality"] == verdict]
        if part.empty:
            continue
        spots = [positions[c] for c in part["channel"]]
        figure.add_trace(go.Scatter(
            x=[s[1] for s in spots], y=[-s[0] for s in spots],
            mode="markers+text", name=f"{STATUS_ICON[verdict]} {verdict}",
            text=[
                f"{c} {STATUS_ICON[verdict]}" for c in part["channel"]
            ],
            textfont={"color": TEXT, "size": 10},
            marker={
                "symbol": "square", "size": 34, "color": "rgba(0,0,0,0)",
                "line": {"color": color, "width": 3},
            },
            customdata=part["reason"].replace("", "no problem found"),
            hovertemplate="Channel %{text}<br>%{customdata}<extra></extra>",
        ))
    style(figure, "Signal quality by channel", height=440)
    figure.update_layout(showlegend=True)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False, scaleanchor="x")
    return figure


def waveform_overlay(
    waveforms: np.ndarray, step_ms: float, channel: int, units: str
) -> go.Figure:
    """Up to 100 single waveforms and their mean."""
    time_ms = np.arange(waveforms.shape[1]) * step_ms
    shown = waveforms[:: max(1, len(waveforms) // 100)][:100]
    # Joined into one trace with gaps, which draws much faster.
    x = np.tile(np.append(time_ms, np.nan), len(shown))
    y = np.column_stack([shown, np.full(len(shown), np.nan)]).ravel()
    figure = go.Figure([
        # Not Scattergl, which is always drawn on top and would hide the mean.
        go.Scatter(
            x=x, y=y, mode="lines", name="Single waveforms",
            line={"width": 1, "color": MUTED}, opacity=0.35, hoverinfo="skip",
        ),
        go.Scatter(
            x=time_ms, y=waveforms.mean(axis=0), mode="lines",
            name=f"Mean of {len(waveforms):,}",
            line={"width": 3, "color": ACCENT},
            hovertemplate="%{x:.2f} ms<br>%{y:.3g} "
                          f"{units}<extra></extra>",
        ),
    ])
    return style(
        figure, f"Spike waveforms, channel {channel}", "Time (ms)", units, 380
    )


def lines_by_channel(
    table: pd.DataFrame, x: str, y: str, title: str, x_label: str,
    y_label: str,
) -> go.Figure:
    """A line for each of up to 8 channels."""
    shown = [int(c) for c in table["channel"].unique()][:8]
    figure = go.Figure()
    for channel in shown:
        part = table[table["channel"] == channel]
        figure.add_trace(go.Scatter(
            x=part[x], y=part[y], mode="lines", name=f"Channel {channel}",
            line={"width": 2, "color": color_for(channel, shown)},
            hovertemplate=f"Channel {channel}<br>%{{x:.3f}}<br>%{{y:.4g}}"
                          "<extra></extra>",
        ))
    return style(figure, title, x_label, y_label, 340)
