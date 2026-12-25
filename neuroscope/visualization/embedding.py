"""Charts of principal components and clusters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from neuroscope.visualization.theme import (
    ACCENT,
    DIVERGING,
    GRID,
    MUTED,
    SERIES,
    SURFACE,
    style,
)


def explained_variance(explained: np.ndarray, count: int = 15) -> go.Figure:
    names = [f"PC{n + 1}" for n in range(min(count, len(explained)))]
    figure = go.Figure(go.Bar(
        x=names, y=explained[: len(names)], marker_color=ACCENT,
        hovertemplate="%{x}: %{y:.1%}<extra></extra>",
    ))
    style(figure, "Variance explained by each component", "", "Share", 300)
    figure.update_yaxes(tickformat=".0%")
    return figure


def component_scatter(
    scores: np.ndarray, times: np.ndarray, labels: np.ndarray | None = None
) -> go.Figure:
    """Each point is one moment. Clusters after the third share grey."""
    groups = [None] if labels is None else sorted(set(labels.tolist()))
    third = scores.shape[1] >= 3
    figure = go.Figure()
    for group in groups:
        inside = (
            np.ones(len(scores), bool) if group is None else labels == group
        )
        place = {"x": scores[inside, 0], "y": scores[inside, 1]}
        marker = {
            "size": 3 if third else 6,
            "color": ACCENT if group is None
            else SERIES[group] if group < 3 else MUTED,
        }
        options = {
            "mode": "markers", "marker": marker,
            "name": "" if group is None else f"Cluster {group + 1}",
            "customdata": times[inside],
            "hovertemplate": "%{customdata:.2f} s<extra></extra>",
        }
        figure.add_trace(
            go.Scatter3d(**place, z=scores[inside, 2], **options) if third
            else go.Scattergl(**place, **options)
        )
    style(figure, "Population activity in component space", "PC1", "PC2", 520)
    if third:
        axis = {"gridcolor": GRID, "backgroundcolor": SURFACE}
        figure.update_layout(scene={
            "xaxis": {"title": "PC1", **axis},
            "yaxis": {"title": "PC2", **axis},
            "zaxis": {"title": "PC3", **axis},
            "bgcolor": SURFACE,
        }, uirevision="keep")
    return figure


def loadings(table: pd.DataFrame) -> go.Figure:
    """How strongly every channel takes part in every component."""
    limit = float(np.abs(table.to_numpy()).max()) or 1.0
    figure = go.Figure(go.Heatmap(
        z=table.to_numpy().T, x=[str(c) for c in table.index],
        y=list(table.columns), colorscale=DIVERGING, zmin=-limit, zmax=limit,
        colorbar={"title": "Loading"},
        hovertemplate="Channel %{x}<br>%{y}: %{z:.2f}<extra></extra>",
    ))
    style(figure, "Channel weights", "Channel", "", 260)
    figure.update_xaxes(type="category", nticks=32)
    return figure
