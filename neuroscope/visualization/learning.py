"""Charts of the Neural Learning Lab."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from neuroscope.core.recording import Recording
from neuroscope.learning.behavior import maze
from neuroscope.learning.behavior.tasks import (
    CONDITIONS,
    FULL,
    NONE,
    PRAISE,
    RANDOM,
    SCOLD,
)
from neuroscope.learning.experiments.base import CONTROL, TREATED
from neuroscope.learning.protocol import TRAINING, Protocol
from neuroscope.learning.statistics import describe
from neuroscope.learning.stimuli import Stimulus
from neuroscope.visualization.electrode_map import channel_position
from neuroscope.visualization.theme import (
    DIVERGING,
    MUTED,
    SEQUENTIAL,
    SERIES,
    TEXT,
    style,
)

GROUP_COLOR = {TREATED: SERIES[0], CONTROL: SERIES[1]}
GROUP_DASH = {TREATED: "solid", CONTROL: "dash"}
CONDITION_COLOR = {FULL: SERIES[0], RANDOM: SERIES[1], PRAISE: SERIES[2],
                   SCOLD: SERIES[3], NONE: MUTED}
CONDITION_DASH = {FULL: "solid", RANDOM: "dash", PRAISE: "dashdot",
                  SCOLD: "longdash", NONE: "dot"}
WHEN_COLOR = {"before": MUTED, "after": SERIES[0]}


def _summary(table: pd.DataFrame, x: str, value: str) -> pd.DataFrame:
    """Mean and 95% interval over cultures, for every ``x``."""
    each = table.groupby([x, "culture"], sort=False)[value].mean()
    rows = {
        place: describe(part) for place, part in
        each.groupby(level=0, sort=False)
    }
    return pd.DataFrame(rows).T


def course(
    table: pd.DataFrame, x: str, value: str, title: str, unit: str,
    names: dict[object, str] | None = None, x_title: str = "",
    level: float | None = None, level_name: str = "",
) -> go.Figure:
    """
    One value over the steps of an experiment, for each group.

    Dots are means, bars their 95% intervals, thin lines single cultures.
    """
    figure = go.Figure()
    order = list(names) if names else list(dict.fromkeys(table[x]))
    label = names or {o: str(o) for o in order}
    for n, group in enumerate(g for g in (TREATED, CONTROL)
                              if g in set(table["group"])):
        part = table[(table["group"] == group) & table[x].isin(order)]
        shift = (n - 0.5) * 0.08
        places = {o: k + shift for k, o in enumerate(order)}
        color = GROUP_COLOR[group]
        xs: list[float | None] = []
        ys: list[float | None] = []
        for _, one in part.groupby("culture"):
            values = one.groupby(x)[value].mean()
            xs += [places[o] for o in order if o in values.index] + [None]
            ys += [float(values[o]) for o in order if o in values.index] + [
                None]
        figure.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", showlegend=False, hoverinfo="skip",
            line={"width": 1, "color": color}, opacity=0.22,
        ))
        found = _summary(part, x, value).reindex(order)
        figure.add_trace(go.Scatter(
            x=[places[o] for o in order], y=found["mean"],
            mode="lines+markers", name=group.capitalize(),
            line={"width": 2, "color": color, "dash": GROUP_DASH[group]},
            marker={"size": 9, "color": color},
            error_y={"type": "data", "symmetric": False, "thickness": 1.5,
                     "color": color, "width": 4,
                     "array": found["high"] - found["mean"],
                     "arrayminus": found["mean"] - found["low"]},
            customdata=[label[o] for o in order],
            hovertemplate="%{customdata}: %{y:.2f} " + unit
                          + f"<extra>{group.capitalize()}</extra>",
        ))
    if level is not None:
        figure.add_hline(
            y=level, line={"color": MUTED, "width": 1, "dash": "dot"},
            annotation_text=level_name, annotation_font={"color": MUTED},
            annotation_position="top left")
    style(figure, title, x_title, unit, 380)
    figure.update_xaxes(tickvals=list(range(len(order))),
                        ticktext=[label[o] for o in order],
                        range=[-0.4, len(order) - 0.6])
    return figure


def response_course(
    trials: pd.DataFrame, protocol: Protocol, value: str, title: str,
    unit: str,
) -> go.Figure:
    """The response to every single stimulus, as the mean over cultures."""
    figure = go.Figure()
    names = list(dict.fromkeys(trials["stimulus"]))
    for n, name in enumerate(names[:len(SERIES)]):
        part = trials[trials["stimulus"] == name]
        found = part.groupby("time_s")[value].mean()
        figure.add_trace(go.Scatter(
            x=found.index / 60, y=found, mode="markers", name=name,
            marker={"size": 8, "color": SERIES[n],
                    "symbol": ("circle", "diamond", "square", "cross")[n % 4]},
            hovertemplate=f"{name}<br>%{{x:.2f}} min: %{{y:.1f}} "
                          f"{unit}<extra></extra>",
        ))
    _shade(figure, protocol)
    style(figure, title, "Time (minutes)", unit, 400)
    figure.update_layout(margin_t=96, legend_y=1.14)
    figure.update_xaxes(range=[0, protocol.duration_s / 60])
    return figure


def _shade(figure: go.Figure, protocol: Protocol) -> None:
    """Training as a band, and the names of the phases that have room."""
    for phase in protocol.phases:
        wide = phase.length_s / protocol.duration_s
        figure.add_vrect(
            x0=phase.start_s / 60, x1=phase.end_s / 60, line_width=0,
            layer="below", fillcolor=MUTED,
            opacity=0.16 if phase.kind == TRAINING else 0.0,
            annotation_text=(
                phase.name if wide >= 0.012 * len(phase.name) else ""),
            annotation_position="top left", annotation_yshift=20,
            annotation_font={"size": 11, "color": MUTED},
        )


def protocol_chart(protocol: Protocol) -> go.Figure:
    """When each stimulus comes."""
    figure = go.Figure()
    names = list(dict.fromkeys(t.stimulus for t in protocol.trials))
    for name in names:
        times = [t.time_s / 60 for t in protocol.trials if t.stimulus == name]
        figure.add_trace(go.Scatter(
            x=times, y=[name] * len(times), mode="markers", name=name,
            showlegend=False,
            marker={"symbol": "line-ns-open", "size": 16, "color": SERIES[0]},
            hovertemplate=f"{name}<br>%{{x:.2f}} min<extra></extra>",
        ))
    if not names:
        figure.add_trace(go.Scatter(x=[0], y=["no stimuli"], mode="markers",
                                    opacity=0, showlegend=False,
                                    hoverinfo="skip"))
    _shade(figure, protocol)
    style(figure, "", "Time (minutes)", "", 150 + 34 * max(1, len(names)))
    figure.update_layout(margin_t=44)
    figure.update_xaxes(range=[0, protocol.duration_s / 60])
    figure.update_yaxes(type="category", autorange="reversed")
    return figure


def stimulus_pictures(stimuli: dict[str, Stimulus]) -> go.Figure:
    """Electrodes of each stimulus on the array, with the order of pulses."""
    figure = make_subplots(1, len(stimuli), subplot_titles=list(stimuli),
                           horizontal_spacing=0.03)
    longest = max((s.length_ms for s in stimuli.values()), default=0)
    for n, stimulus in enumerate(stimuli.values(), 1):
        picture = stimulus.picture()
        row, column = np.nonzero(np.isfinite(picture))
        rest_row, rest_column = np.nonzero(~np.isfinite(picture))
        figure.add_trace(go.Scatter(
            x=rest_column, y=rest_row, mode="markers", hoverinfo="skip",
            marker={"size": 7, "color": "#2B3240"}, showlegend=False,
        ), 1, n)
        times = picture[row, column]
        figure.add_trace(go.Scatter(
            x=column, y=row, mode="markers+text", showlegend=False,
            text=[f"{t:.0f}" for t in times] if longest else None,
            textposition="top center", textfont={"size": 11, "color": TEXT},
            marker={"size": 13, "color": SERIES[0]},
            customdata=np.c_[column * 8 + row, times],
            hovertemplate="Electrode %{customdata[0]}<br>"
                          "%{customdata[1]:.0f} ms<extra></extra>",
        ), 1, n)
    style(figure, height=270)
    figure.update_layout(margin={"l": 10, "r": 10, "t": 34, "b": 10})
    figure.update_xaxes(visible=False, range=[-0.8, 7.8], constrain="domain")
    figure.update_yaxes(visible=False, range=[7.8, -1.2])
    for n in range(1, len(stimuli) + 1):
        figure.update_yaxes(scaleanchor=f"x{n if n > 1 else ''}", col=n)
    return figure


def array_values(
    values: dict[int, float], title: str, unit: str, signed: bool = False,
    limit: float | None = None, marked: tuple[int, ...] = (),
) -> go.Figure:
    """One value for every electrode, at its place on the 8 x 8 array."""
    picture, text = np.full((8, 8), np.nan), np.full((8, 8), "", object)
    for channel, value in values.items():
        place = channel_position(channel)
        picture[place] = value
        text[place] = f"{channel}{'*' if channel in marked else ''}"
    top = limit or float(np.nanmax(np.abs(picture), initial=0)) or 1.0
    figure = go.Figure(go.Heatmap(
        z=picture, text=text, texttemplate="%{text}", xgap=2, ygap=2,
        zmin=-top if signed else 0, zmax=top,
        colorscale=DIVERGING if signed else SEQUENTIAL,
        # Plotly picks dark or light text by the colour below it.
        textfont={"size": 10}, colorbar={"title": unit},
        hovertemplate="Electrode %{text}<br>%{z:.2f} " + unit
                      + "<extra></extra>",
    ))
    style(figure, title, height=420)
    figure.update_xaxes(visible=False, constrain="domain")
    figure.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return figure


def confusion(table: pd.DataFrame, title: str) -> go.Figure:
    """How often each pattern was taken for each other one."""
    grid = table.groupby(["shown", "answered"])["percent"].mean().unstack()
    figure = go.Figure(go.Heatmap(
        z=grid, x=list(grid.columns), y=list(grid.index), zmin=0, zmax=100,
        colorscale=SEQUENTIAL, xgap=2, ygap=2, texttemplate="%{z:.0f}%",
        showscale=False,
        hovertemplate="Shown %{y}, named %{x}<br>%{z:.0f}%<extra></extra>",
    ))
    style(figure, title, "Named by the classifier", "Shown", 330)
    figure.update_xaxes(type="category")
    figure.update_yaxes(type="category", autorange="reversed")
    return figure


def raster(recording: Recording, protocol: Protocol, stimulus: str,
           electrode: int, before_ms: float = 50, after_ms: float = 150
           ) -> go.Figure:
    """Spikes of one electrode around every stimulus, trial below trial."""
    spikes = recording.spikes
    times = np.sort(spikes.loc[spikes["channel"] == electrode,
                               "timestamp_s"].to_numpy(float))
    xs, ys = [], []
    trials = [t for t in protocol.trials if t.stimulus == stimulus]
    for n, trial in enumerate(trials, 1):
        a, b = np.searchsorted(times, [trial.time_s - before_ms / 1000,
                                       trial.time_s + after_ms / 1000])
        xs += list(1000 * (times[a:b] - trial.time_s))
        ys += [n] * (b - a)
    figure = go.Figure(go.Scattergl(
        x=xs, y=ys, mode="markers",
        marker={"symbol": "line-ns-open", "size": 6, "color": SERIES[0]},
        hovertemplate="Trial %{y}<br>%{x:.1f} ms<extra></extra>",
    ))
    figure.add_vline(x=0, line={"color": MUTED, "width": 1, "dash": "dot"})
    for n in range(1, len(trials)):
        if trials[n].phase != trials[n - 1].phase:
            figure.add_hline(
                y=n + 0.5, line={"color": MUTED, "width": 1},
                annotation_text=trials[n].phase,
                annotation_position="bottom right",
                annotation_font={"size": 11, "color": MUTED})
    style(figure, f"Electrode {electrode}, stimulus {stimulus}",
          "Time from the first pulse (ms)", "Trial", 420)
    figure.update_xaxes(range=[-before_ms, after_ms])
    figure.update_yaxes(range=[len(trials) + 1, 0])
    return figure


def spectrum(table: pd.DataFrame, group: str) -> go.Figure:
    """Spectrum of the population rate before and after, one group."""
    figure = go.Figure()
    part = table[table["group"] == group]
    for phase, values in part.groupby("phase", sort=False):
        mean = values.groupby("frequency_hz")["power"].mean()
        figure.add_trace(go.Scatter(
            x=mean.index, y=mean, mode="lines", name=str(phase).capitalize(),
            line={"width": 2, "color": WHEN_COLOR.get(phase, SERIES[2])},
            hovertemplate="%{x:.1f} Hz: %{y:.3g}<extra></extra>",
        ))
    style(figure, f"Population rate, {group}", "Frequency (Hz)",
          "Power (spikes²/s²/Hz)", 340)
    figure.update_yaxes(type="log")
    return figure


def correlations(table: pd.DataFrame, title: str, limit: float) -> go.Figure:
    """Correlation of every pair of electrodes."""
    grid = table.pivot(index="first", columns="second", values="correlation")
    picture = grid.to_numpy(float).copy()
    np.fill_diagonal(picture, np.nan)
    names = [str(c) for c in grid.index]
    figure = go.Figure(go.Heatmap(
        z=picture, x=names, y=names, zmin=-limit, zmax=limit,
        colorscale=DIVERGING, colorbar={"title": "r"},
        hovertemplate="%{y} and %{x}<br>r = %{z:.2f}<extra></extra>",
    ))
    style(figure, title, "Electrode", "Electrode", 420)
    figure.update_xaxes(type="category", nticks=12, constrain="domain")
    figure.update_yaxes(type="category", nticks=12, autorange="reversed",
                        scaleanchor="x")
    return figure


def scores(table: pd.DataFrame, name: str, best: float | None = None
           ) -> go.Figure:
    """
    Performance over the sessions, for every kind of feedback.

    ``best`` marks the score that nobody can beat on average.
    """
    value, unit = "score", "%"
    figure = go.Figure()
    for condition in CONDITIONS:
        part = table[table["group"] == condition]
        if part.empty:
            continue
        found = _summary(part, "minute", value)
        color = CONDITION_COLOR[condition]
        if condition in (FULL, RANDOM):
            figure.add_trace(go.Scatter(
                x=[*found.index, *found.index[::-1]],
                y=[*found["high"], *found["low"][::-1]], fill="toself",
                fillcolor=color, opacity=0.16, line={"width": 0},
                hoverinfo="skip", showlegend=False,
            ))
        figure.add_trace(go.Scatter(
            x=found.index, y=found["mean"], mode="lines",
            name=condition.capitalize(),
            line={"width": 2, "color": color,
                  "dash": CONDITION_DASH[condition]},
            hovertemplate="Minute %{x:.0f}: %{y:.1f} " + unit
                          + f"<extra>{condition.capitalize()}</extra>",
        ))
    ends = table.groupby("session")["minute"].agg(["min", "max"])
    for session in ends.index[1:]:
        edge = (ends.loc[session - 1, "max"] + ends.loc[session, "min"]) / 2
        figure.add_vline(
            x=edge, line={"color": MUTED, "width": 1, "dash": "dot"},
            annotation_text=f"Session {session}",
            annotation_position="bottom right",
            annotation_font={"size": 11, "color": MUTED})
    if best is not None:
        figure.add_hline(
            y=best, line={"color": MUTED, "width": 1, "dash": "dash"},
            annotation_text=f"Best possible, {best:.0f}%",
            annotation_position="top left",
            annotation_font={"size": 11, "color": MUTED})
    style(figure, f"{name} over the sessions", "Minutes of play", f"{name} ({unit})", 430)
    figure.update_layout(margin_t=90, legend_y=1.08)
    return figure


def success_share(history: pd.DataFrame, conditions: tuple[str, ...],
                  last: int = 20) -> go.Figure:
    """Share of good outcomes among the last trials of one network."""
    figure = go.Figure()
    for condition in conditions:
        part = history[history["group"] == condition].reset_index(drop=True)
        share = 100 * (part["outcome"] > 0).rolling(
            last, min_periods=last).mean()
        figure.add_trace(go.Scatter(
            x=part.index + 1, y=share, mode="lines",
            name=condition.capitalize(),
            line={"width": 2, "color": CONDITION_COLOR[condition],
                  "dash": CONDITION_DASH[condition]},
            hovertemplate="Trial %{x}: %{y:.0f}%<extra>"
                          + condition.capitalize() + "</extra>",
        ))
    style(figure, f"One network, share of successes in its last {last} trials",
          "Trial", "Successes (%)", 340)
    figure.update_yaxes(range=[0, 100])
    return figure


def field_trail(frames: list[dict[str, object]], title: str) -> go.Figure:
    """Where the walker went on the field of the navigation task."""
    walls = np.argwhere(~maze.free())
    figure = go.Figure(go.Scatter(
        x=walls[:, 0], y=walls[:, 1], mode="markers", name="Obstacle",
        marker={"symbol": "square", "size": 24, "color": "#39445A"},
        hoverinfo="skip",
    ))
    places = np.array([f["game"] for f in frames], float)
    figure.add_trace(go.Scatter(
        x=places[:, 0], y=places[:, 1], mode="lines", name="Way",
        line={"width": 2, "color": SERIES[0]}, hoverinfo="skip"))
    targets = np.unique(places[:, 3:5], axis=0)
    figure.add_trace(go.Scatter(
        x=targets[:, 0], y=targets[:, 1], mode="markers", name="Target",
        marker={"symbol": "star", "size": 14, "color": SERIES[3]},
        hovertemplate="Target<extra></extra>"))
    style(figure, title, height=400)
    figure.update_xaxes(visible=False, range=[-0.6, 7.6], constrain="domain")
    figure.update_yaxes(visible=False, range=[-0.6, 7.6], scaleanchor="x")
    return figure


def session_forest(table: pd.DataFrame, title: str) -> go.Figure:
    """The main comparison of several sessions, with 95% intervals."""
    table = table.sort_values("session", ascending=False)
    names = [f"{t[:10]} {t[11:19]}" for t in table["created_utc"]]
    # Two sessions of the same second still need their own row.
    names = [n if names.count(n) == 1 else f"{n} ({k + 1})"
             for k, n in enumerate(names)]
    figure = go.Figure(go.Scatter(
        x=table["difference"], y=names, mode="markers",
        marker={"size": 10, "color": SERIES[0]},
        error_x={"type": "data", "symmetric": False, "thickness": 2,
                 "color": SERIES[0], "width": 5,
                 "array": table["high"] - table["difference"],
                 "arrayminus": table["difference"] - table["low"]},
        customdata=table[["result", "cultures", "origin"]],
        hovertemplate="%{y}<br>%{x:+.2f}<br>%{customdata[0]}, "
                      "%{customdata[1]} cultures, %{customdata[2]}"
                      "<extra></extra>",
    ))
    figure.add_vline(x=0, line={"color": MUTED, "width": 1, "dash": "dot"})
    style(figure, title, "Difference to the control, with 95% interval", "",
          130 + 34 * len(table))
    figure.update_yaxes(type="category", autorange="reversed")
    return figure
