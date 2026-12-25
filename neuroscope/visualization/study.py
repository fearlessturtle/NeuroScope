"""Charts of the case study and of experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from neuroscope.core.experiment import CLOSED, CONTROL, ExperimentPlan
from neuroscope.core.teaching import CONDITIONS, SCRAMBLED, SILENT, TAUGHT
from neuroscope.visualization.electrode_map import channel_position
from neuroscope.visualization.theme import (
    DIVERGING,
    MUTED,
    SEQUENTIAL,
    SERIES,
    TEXT,
    style,
)

STATE_COLOR = {"open": SERIES[0], "closed": SERIES[1]}
CONDITION_COLOR = {CLOSED: SERIES[0], CONTROL: SERIES[1]}


def eyes_spectrum(
    frequencies: list[float], opened: list[float], closed: list[float],
    title: str, band_hz: tuple[float, float],
) -> go.Figure:
    """Power in decibels with eyes open and closed."""
    x = np.asarray(frequencies)
    shown = (x >= 1) & (x <= 40)
    figure = go.Figure()
    for state, values in (("open", opened), ("closed", closed)):
        figure.add_trace(go.Scatter(
            x=x[shown], y=np.asarray(values)[shown], mode="lines",
            name=f"Eyes {state}", line={"width": 2,
                                        "color": STATE_COLOR[state]},
            hovertemplate=f"Eyes {state}<br>%{{x:.1f}} Hz<br>%{{y:.1f}} dB"
                          "<extra></extra>",
        ))
    figure.add_vrect(
        x0=band_hz[0], x1=band_hz[1], line_width=0, layer="below",
        fillcolor=MUTED, opacity=0.12, annotation_text="Alpha",
        annotation_position="bottom left",
        annotation_font={"size": 11, "color": MUTED},
    )
    return style(figure, title, "Frequency (Hz)", "Power (dB re 1 uV²/Hz)",
                 400)


def person_changes(changes: dict[str, float], median: float) -> go.Figure:
    """One dot per person, sorted."""
    ordered = sorted(changes.items(), key=lambda item: item[1])
    figure = go.Figure(go.Scatter(
        x=[v for _, v in ordered], y=[n for n, _ in ordered], mode="markers",
        marker={"size": 9, "color": SERIES[1]},
        hovertemplate="%{y}: %{x:+.1f} dB<extra></extra>",
    ))
    figure.add_vline(x=0, line={"color": MUTED, "width": 1})
    figure.add_vline(
        x=median, line={"color": TEXT, "width": 1, "dash": "dot"},
        annotation_text=f"Median {median:+.1f} dB",
        annotation_position="bottom right", annotation_font={"color": TEXT},
    )
    style(figure, "Change of alpha power in each person",
          "Eyes closed against open (dB)", "", 620)
    figure.update_yaxes(type="category", tickfont={"size": 10})
    return figure


def head_map(
    values: dict[str, float], places: dict[str, tuple[float, float]],
    title: str,
) -> go.Figure:
    """Electrodes seen from above. Only measured points, no interpolation."""
    turn = np.linspace(0, 2 * np.pi, 100)
    figure = go.Figure([
        go.Scatter(x=np.cos(turn), y=np.sin(turn), mode="lines",
                   line={"color": MUTED, "width": 1}, hoverinfo="skip"),
        go.Scatter(x=[-0.1, 0, 0.1], y=[0.995, 1.12, 0.995], mode="lines",
                   line={"color": MUTED, "width": 1}, hoverinfo="skip"),
    ])
    names = list(values)
    level = np.array([values[n] for n in names])
    low, high = min(0.0, float(level.min())), float(level.max())
    share = (level - low) / ((high - low) or 1)
    figure.add_trace(go.Scatter(
        x=[places[n][0] for n in names], y=[places[n][1] for n in names],
        mode="markers+text", text=names,
        textfont={"size": 9, "color": [
            "#0B0B0B" if s > 0.6 else TEXT for s in share
        ]},
        marker={"size": 29, "color": level, "colorscale": SEQUENTIAL,
                "cmin": low, "cmax": high, "showscale": True,
                "colorbar": {"title": "dB"}},
        customdata=level,
        hovertemplate="%{text}: %{customdata:+.1f} dB<extra></extra>",
    ))
    style(figure, title, height=560)
    figure.update_layout(showlegend=False)
    figure.update_xaxes(visible=False, range=[-1.3, 1.3])
    figure.update_yaxes(visible=False, range=[-1.25, 1.25], scaleanchor="x")
    return figure


def followed_by_phase(table: pd.DataFrame) -> go.Figure:
    """Trigger-to-target link in every phase. Bars show the range."""
    figure = go.Figure()
    for condition in (CLOSED, CONTROL):
        part = table.loc[condition]
        middle = part["median"]["followed_percent"]
        figure.add_trace(go.Bar(
            x=[p.capitalize() for p in part.index], y=middle,
            name=condition.capitalize(),
            marker_color=CONDITION_COLOR[condition],
            error_y={
                "type": "data", "symmetric": False, "color": TEXT,
                "thickness": 1,
                "array": part["highest"]["followed_percent"] - middle,
                "arrayminus": middle - part["lowest"]["followed_percent"],
            },
            hovertemplate="%{x}: %{y:.0f} %<extra>"
                          + condition.capitalize() + "</extra>",
        ))
    style(figure, "Followed within 50 ms", "",
          "Share of trigger spikes (%)", 380)
    figure.update_layout(bargap=0.35, bargroupgap=0.06)
    return figure


def experiment_raster(
    plan: ExperimentPlan, spikes: pd.DataFrame, pulses: np.ndarray
) -> go.Figure:
    """Trigger and stimulated channels with the pulses between them."""
    channels = [*plan.trigger_channels, *plan.stimulate_channels]
    labels = [f"Trigger {c}" for c in plan.trigger_channels] + [
        f"Stimulated {c}" for c in plan.stimulate_channels
    ]
    figure = go.Figure()
    for channel, label in zip(channels, labels):
        times = spikes.loc[spikes["channel"] == channel, "timestamp_s"]
        figure.add_trace(go.Scatter(
            x=times, y=[label] * len(times), mode="markers", showlegend=False,
            marker={"symbol": "line-ns-open", "size": 14,
                    "color": SERIES[0]},
            hovertemplate=f"{label}<br>%{{x:.3f}} s<extra></extra>",
        ))
    figure.add_trace(go.Scatter(
        x=pulses, y=["Pulses"] * len(pulses), mode="markers",
        showlegend=False,
        marker={"symbol": "triangle-up", "size": 9, "color": SERIES[1]},
        hovertemplate="Pulse<br>%{x:.3f} s<extra></extra>",
    ))
    for name, (first, last) in plan.phases().items():
        if last > first:
            figure.add_vrect(
                x0=first, x1=last, line_width=0, layer="below",
                fillcolor=MUTED,
                opacity=0.10 if name == "stimulation" else 0.0,
                annotation_text=name.capitalize(),
                annotation_position="top left", annotation_yshift=18,
                annotation_font={"size": 11, "color": MUTED},
            )
    style(figure, "Closed loop: spikes and pulses", "Time (s)", "",
          170 + 45 * (len(channels) + 1))
    figure.update_layout(margin_t=70)
    figure.update_yaxes(
        type="category",
        categoryorder="array", categoryarray=["Pulses", *labels[::-1]],
    )
    return figure


def array_change(change: pd.DataFrame, plan: ExperimentPlan) -> go.Figure:
    """Rise and fall of the rate at every electrode of the 8 x 8 array."""
    values, labels = np.full((8, 8), np.nan), np.full((8, 8), "", object)
    for row in change.itertuples():
        place = channel_position(row.channel)
        values[place] = row.change_hz
        mark = ("T" if row.channel in plan.trigger_channels else
                "S" if row.channel in plan.stimulate_channels else "")
        labels[place] = f"{row.channel} {mark}".strip()
    limit = float(np.nanmax(np.abs(values))) or 1.0
    figure = go.Figure(go.Heatmap(
        z=values, text=labels, texttemplate="%{text}", xgap=2, ygap=2,
        colorscale=DIVERGING, zmin=-limit, zmax=limit,
        textfont={"color": TEXT}, colorbar={"title": "Hz"},
        hovertemplate="Channel %{text}<br>%{z:+.2f} Hz<extra></extra>",
    ))
    style(figure, "Change of the rate, stimulation against baseline",
          height=460)
    figure.update_xaxes(visible=False, constrain="domain")
    figure.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return figure


def around_triggers(
    curves: dict[str, pd.DataFrame], title: str
) -> go.Figure:
    """Rate of the stimulated channels around trigger spikes."""
    figure = go.Figure()
    for condition, table in curves.items():
        figure.add_trace(go.Scatter(
            x=table["time_ms"], y=table["rate_hz"], mode="lines",
            name=condition.capitalize(),
            line={"width": 2, "color": CONDITION_COLOR[condition],
                  "shape": "hvh"},
            hovertemplate="%{x:.0f} ms: %{y:.1f} Hz<extra>"
                          + condition.capitalize() + "</extra>",
        ))
    figure.add_vline(x=0, line={"color": MUTED, "width": 1, "dash": "dot"})
    return style(figure, title, "Time from the trigger spike (ms)",
                 "Rate (Hz)", 380)


LESSON_COLOR = {TAUGHT: SERIES[0], SCRAMBLED: SERIES[1], SILENT: MUTED}
LESSON_DASH = {TAUGHT: "solid", SCRAMBLED: "dash", SILENT: "dot"}


def learning_curve(scores: pd.DataFrame, name: str) -> go.Figure:
    """Mean score over the lesson, with the middle half of the networks."""
    figure = go.Figure()
    for condition in CONDITIONS:
        part = scores[scores["condition"] == condition]
        groups = part.groupby("minute")["score"]
        mean, low, high = groups.mean(), groups.quantile(.25), groups.quantile(.75)
        color = LESSON_COLOR[condition]
        figure.add_trace(go.Scatter(
            x=[*mean.index, *mean.index[::-1]], y=[*high, *low[::-1]],
            fill="toself", fillcolor=color, opacity=0.16, line={"width": 0},
            hoverinfo="skip", showlegend=False,
        ))
        figure.add_trace(go.Scatter(
            x=mean.index, y=mean, mode="lines", name=condition.capitalize(),
            line={"color": color, "width": 2.5,
                  "dash": LESSON_DASH[condition]},
            hovertemplate=f"{condition.capitalize()}<br>Minute %{{x:.1f}}"
                          "<br>%{y:.0f}%<extra></extra>",
        ))
    style(figure, f"{name} during the lesson", "Minutes", f"{name} (%)", 400)
    figure.update_yaxes(range=[0, 100])
    return figure


def connection_map(
    weights: np.ndarray, moves: tuple[str, ...], title: str,
) -> go.Figure:
    """How strongly each sensory electrode drives each move."""
    figure = go.Figure(go.Heatmap(
        z=weights.T, x=[str(n + 1) for n in range(len(weights))],
        y=list(moves), zmin=0, zmax=1, colorscale=SEQUENTIAL, xgap=2, ygap=2,
        colorbar={"title": "Strength"},
        hovertemplate="Sense %{x} to %{y}<br>%{z:.2f}<extra></extra>",
    ))
    style(figure, title, "Sensory electrode", "", 260)
    return figure
