"""Charts of spectra, bands and spectrograms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from neuroscope.visualization.theme import (
    MUTED,
    SEQUENTIAL,
    SERIES,
    color_for,
    style,
)


def spectrum(
    frequencies: np.ndarray,
    values: np.ndarray,
    channel_ids: list[int],
    title: str,
    y_label: str,
    max_hz: float | None = None,
    log_y: bool = True,
    bands: dict[str, tuple[float, float]] | None = None,
) -> go.Figure:
    """Spectra of up to 8 channels, with the bands marked."""
    shown = channel_ids[:8]
    keep = frequencies > 0
    if max_hz:
        keep &= frequencies <= max_hz
    x, y = frequencies[keep], values[keep]
    if len(x) > 5_000:
        # Keep the highest point of each stretch, so no peak disappears.
        size = int(np.ceil(len(x) / 5_000))
        whole = len(x) // size * size
        blocks = y[:whole].reshape(-1, size, y.shape[1])
        x, y = x[:whole:size] + (x[1] - x[0]) * (size - 1) / 2, blocks.max(1)
    figure = go.Figure()
    for column, channel in enumerate(shown):
        figure.add_trace(go.Scatter(
            x=x, y=y[:, column], mode="lines", name=f"Channel {channel}",
            line={"width": 2, "color": color_for(channel, shown)},
            hovertemplate=(
                f"Channel {channel}<br>%{{x:.2f}} Hz<br>%{{y:.3g}}"
                "<extra></extra>"
            ),
        ))
    style(figure, title, "Frequency (Hz)", y_label, 420)
    if log_y:
        figure.update_yaxes(type="log", exponentformat="power")
    top = x[-1] if len(x) else 0
    for number, (name, (low, high)) in enumerate((bands or {}).items()):
        if low >= top:
            continue
        figure.add_vrect(
            x0=low, x1=min(high, top), line_width=0, layer="below",
            fillcolor=MUTED, opacity=0.10 if number % 2 else 0.03,
            annotation_text=name if (high - low) > top / 25 else "",
            annotation_position="bottom left",
            annotation_font={"size": 10, "color": MUTED},
        )
    return figure


def band_bars(
    table: pd.DataFrame, group: str = "channel", value: str = "relative_power",
    title: str = "Share of power in each band",
) -> go.Figure:
    """Bands side by side for up to 8 channels or recordings."""
    figure = go.Figure()
    for number, name in enumerate(list(table[group].unique())[:8]):
        part = table[table[group] == name]
        label = f"Channel {name}" if group == "channel" else str(name)
        figure.add_trace(go.Bar(
            x=part["band"], y=part[value], name=label,
            marker_color=SERIES[number],
            hovertemplate=f"{label}<br>%{{x}}: %{{y:.3g}}<extra></extra>",
        ))
    style(
        figure, title, "",
        "Share of band total" if value == "relative_power" else "Power", 340,
    )
    if value == "relative_power":
        figure.update_yaxes(tickformat=".0%")
    figure.update_layout(bargap=0.25, bargroupgap=0.08)
    return figure


def band_heatmap(table: pd.DataFrame, title: str) -> go.Figure:
    """Relative power of all channels in every band."""
    grid = table.pivot(index="band", columns="channel",
                       values="relative_power")
    grid = grid.reindex(list(table["band"].unique()))
    figure = go.Figure(go.Heatmap(
        z=grid.to_numpy(), x=[str(c) for c in grid.columns], y=grid.index,
        colorscale=SEQUENTIAL, zmin=0,
        colorbar={"title": "Share", "tickformat": ".0%"},
        hovertemplate="Channel %{x}<br>%{y}: %{z:.1%}<extra></extra>",
    ))
    style(figure, title, "Channel", "", 300)
    figure.update_xaxes(type="category", nticks=32)
    return figure


def spectrogram(
    frequencies: np.ndarray, times: np.ndarray, power: np.ndarray,
    channel: int, units: str,
) -> go.Figure:
    """Power in decibels over time and frequency."""
    if len(frequencies) > 600:
        size = int(np.ceil(len(frequencies) / 600))
        whole = len(frequencies) // size * size
        frequencies = frequencies[:whole].reshape(-1, size).mean(axis=1)
        power = power[:whole].reshape(len(frequencies), size, -1).mean(axis=1)
    if len(times) > 1_500:
        step = int(np.ceil(len(times) / 1_500))
        times, power = times[::step], power[:, ::step]
    floor = max(float(power.max()) * 1e-12, 1e-30)
    level = 10 * np.log10(np.maximum(power, floor))
    low, high = np.percentile(level, [2, 99.8])
    figure = go.Figure(go.Heatmap(
        x=times, y=frequencies, z=level, colorscale=SEQUENTIAL,
        zmin=low, zmax=max(high, low + 1),
        colorbar={"title": f"dB re 1 {units}²/Hz"},
        hovertemplate="%{x:.2f} s<br>%{y:.1f} Hz<br>%{z:.1f} dB"
                      "<extra></extra>",
    ))
    return style(
        figure, f"Spectrogram, channel {channel}", "Time (s)",
        "Frequency (Hz)", 420,
    )
