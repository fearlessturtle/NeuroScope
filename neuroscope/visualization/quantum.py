"""Charts of the double slit and of a qubit."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from neuroscope.core import quantum
from neuroscope.visualization.theme import MUTED, SERIES, TEXT, style


def screen(landed: np.ndarray, watched: float, bins: int = 40) -> go.Figure:
    """Where electrons landed, with what quantum physics expects."""
    edge = np.linspace(-quantum.SCREEN, quantum.SCREEN, bins + 1)
    middle = (edge[1:] + edge[:-1]) / 2
    counts, _ = np.histogram(landed, edge)
    fine = np.linspace(-quantum.SCREEN, quantum.SCREEN, 400)
    share = quantum.pattern(fine, watched)
    expected = share / share.mean() * len(landed) / bins
    figure = go.Figure([
        go.Bar(x=middle, y=counts, name="Electrons that landed",
               marker={"color": SERIES[0], "line": {"width": 0}},
               hovertemplate="%{y} electrons<extra></extra>"),
        go.Scatter(x=fine, y=expected, mode="lines", name="Expected",
                   line={"color": SERIES[1], "width": 2}, hoverinfo="skip"),
    ])
    style(figure, "Electrons on the screen",
          "Place on the screen, in stripes from the middle", "Electrons", 360)
    figure.update_layout(bargap=0.15)
    return figure


def dots(landed: np.ndarray, seed: int = 0) -> go.Figure:
    """Every electron as one dot. The height on the screen has no meaning."""
    height = np.random.default_rng(seed).random(len(landed))
    figure = go.Figure(go.Scattergl(
        x=landed, y=height, mode="markers", hoverinfo="skip",
        marker={"size": 4, "color": SERIES[0], "opacity": 0.8}))
    style(figure, "Each electron is one dot", height=230)
    figure.update_xaxes(range=[-quantum.SCREEN, quantum.SCREEN],
                        showticklabels=False)
    figure.update_yaxes(visible=False)
    return figure


def qubit_chance(angle: float, share_up: float, asked: int) -> go.Figure:
    """Chance of the answer up for every angle, and what was measured."""
    angles = np.linspace(0, 360, 181)
    figure = go.Figure([
        go.Scatter(x=angles, y=100 * quantum.chance_up(angles), mode="lines",
                   name="Expected", line={"color": MUTED, "width": 2},
                   hovertemplate="%{x:.0f} degrees: %{y:.0f}%<extra></extra>"),
        go.Scatter(x=[angle], y=[100 * share_up], mode="markers",
                   name=f"Measured, {asked:,} qubits",
                   marker={"size": 13, "color": SERIES[0],
                           "line": {"width": 2, "color": TEXT}},
                   hovertemplate="%{y:.1f}% up<extra></extra>"),
    ])
    style(figure, "How often the qubit answers up", "Angle from up (degrees)",
          "Answers up (%)", 340)
    figure.update_xaxes(tickvals=list(range(0, 361, 45)))
    figure.update_yaxes(range=[-4, 104])
    return figure
