"""Charts of the networks at the piano."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from neuroscope.learning.piano import culture, score
from neuroscope.visualization.theme import MUTED, SERIES, style

COLOR = {culture.ASLEEP: SERIES[0], culture.AWAKE: SERIES[1],
         culture.RANDOM: SERIES[2], culture.NONE: MUTED}
DASH = {culture.ASLEEP: "solid", culture.AWAKE: "solid",
        culture.RANDOM: "dash", culture.NONE: "dot"}
PART_COLOR = {"hand": SERIES[0], "bass": SERIES[1], "tune": SERIES[2]}
PART_NAME = {"hand": "Triplets", "bass": "Bass", "tune": "Tune"}


def lessons(scores: pd.DataFrame) -> go.Figure:
    """Right notes of every group, with the breaks between the lessons."""
    figure = go.Figure()
    for condition, part in scores.groupby("condition", sort=False):
        mean = part.groupby("place")["score"].mean()
        figure.add_trace(go.Scatter(
            x=mean.index + 1, y=mean, mode="lines+markers",
            name=condition.capitalize(), marker={"size": 5},
            line={"color": COLOR[condition], "dash": DASH[condition],
                  "width": 2.5},
            hovertemplate=condition.capitalize()
            + "<br>%{y:.0f}%<extra></extra>",
        ))
    for lesson in range(1, int(scores["lesson"].max())):
        figure.add_vline(x=lesson * culture.PARTS + 0.5,
                         line={"color": MUTED, "dash": "dot", "width": 1})
    figure.add_hline(y=100 / len(culture.KEYS),
                     line={"color": MUTED, "width": 1},
                     annotation_text="Guessing",
                     annotation_position="bottom right")
    style(figure, "Right notes over the lessons", "Fifths of a lesson, breaks "
          "are dotted", "Right notes (%)", 420)
    figure.update_yaxes(range=[0, 100])
    figure.update_layout(legend={"x": 0, "xanchor": "left", "y": -0.2,
                                 "yanchor": "top"}, margin_b=90)
    return figure


def take(frames: list[dict[str, object]], title: str) -> go.Figure:
    """What one network played, and what the score says."""
    figure = go.Figure()
    right = np.array([culture.KEYS.index(culture.PHRASE[f["step"]])
                      for f in frames])
    key = np.array([f["key"] for f in frames])
    time = np.array([f["time_s"] for f in frames])
    figure.add_trace(go.Scatter(
        x=time, y=right, mode="markers", name="Score",
        marker={"symbol": "square-open", "size": 13, "color": MUTED},
        hoverinfo="skip"))
    for good, name, color in ((True, "Right", SERIES[0]),
                              (False, "Wrong", SERIES[1])):
        chosen = (key == right) == good
        figure.add_trace(go.Scatter(
            x=time[chosen], y=key[chosen], mode="markers", name=name,
            marker={"symbol": "square", "size": 9, "color": color},
            hovertemplate=name + "<br>%{x:.1f} s<extra></extra>"))
    style(figure, title, "Time (s)", "Key", 300)
    figure.update_yaxes(tickvals=list(range(len(culture.KEYS))),
                        ticktext=[score.name(k) for k in culture.KEYS])
    return figure


def slow_waves(sleep: list[dict[str, object]], seconds: float = 20.0
               ) -> go.Figure:
    """Spikes of the key electrodes in the first seconds of a sleep."""
    shown = [f for f in sleep if f["time_s"] < seconds]
    x, y = [], []
    for frame in shown:
        for electrode, count in enumerate(frame["spikes"]):
            if count:
                x.append(frame["time_s"])
                y.append(electrode + 1)
    figure = go.Figure(go.Scatter(
        x=x, y=y, mode="markers",
        marker={"symbol": "line-ns-open", "size": 7, "color": SERIES[0]},
        hovertemplate="%{x:.2f} s<extra></extra>"))
    return style(figure, "The last sleep, with slow waves", "Time (s)",
                 "Electrode of the keys", 300)


def errors(values: tuple[float, ...]) -> go.Figure:
    figure = go.Figure(go.Scatter(
        x=np.arange(1, len(values) + 1), y=values, mode="lines",
        line={"color": SERIES[0], "width": 2},
        hovertemplate="Pass %{x}<br>%{y:.2f}<extra></extra>"))
    style(figure, "How wrong it is while it learns", "Pass", "Error", 300)
    figure.update_yaxes(rangemode="tozero")
    return figure


def roll(notes: list[tuple[float, float, int, str]], title: str,
         asleep: list[tuple[float, float]] | None = None) -> go.Figure:
    """Music as a piano roll."""
    figure = go.Figure()
    for part, color in PART_COLOR.items():
        x: list[float | None] = []
        y: list[int | None] = []
        for start, length, note, which in notes:
            if which == part:
                x += [start, start + length * 0.9, None]
                y += [note, note, None]
        if x:
            figure.add_trace(go.Scatter(
                x=x, y=y, mode="lines", name=PART_NAME[part],
                line={"color": color, "width": 5}, hoverinfo="skip"))
    for start, end in asleep or ():
        figure.add_vrect(x0=start, x1=end, line_width=0, fillcolor=MUTED,
                         opacity=0.18, layer="below")
    style(figure, title, "Time (s)", "Note", 340)
    pitches = sorted({n[2] for n in notes})
    marks = pitches[::max(1, len(pitches) // 10)]
    figure.update_yaxes(tickvals=marks, ticktext=[score.name(n) for n in marks])
    return figure
