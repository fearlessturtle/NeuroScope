"""Recordings side by side."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from neuroscope.core.comparison import (
    cautions,
    compare_bands,
    compare_channel_rates,
    overview,
)
from neuroscope.core.recording import EEG, Recording
from neuroscope.ui import state
from neuroscope.ui.components import (
    ORIGIN_LOOK,
    chart,
    header,
    method_note,
    number,
    section,
    table,
)
from neuroscope.visualization import frequency_visualization as fv
from neuroscope.visualization.theme import ACCENT, MUTED, style


def render(recording: Recording | None) -> None:
    header("Comparison", "The same measures for several recordings.", None)
    library = state.library()
    if len(library) < 2:
        st.info(
            "Load at least 2 recordings under Data Acquisition. A cleaned "
            "copy or one with newly detected spikes counts as well."
        )
        return
    keys = st.multiselect(
        "Recordings", list(library), list(library)[:4], max_selections=8,
        format_func=lambda k: library[k].name,
    )
    if len(keys) < 2:
        st.info("Choose at least 2 recordings.")
        return
    chosen = {library[k].name: library[k] for k in keys}
    st.caption(" · ".join(
        f"{ORIGIN_LOOK[r.origin][0]} {name}: {r.origin}"
        for name, r in chosen.items()
    ))
    for warning in cautions(list(chosen.values())):
        st.warning(warning)

    with section("Overview"):
        columns = {
            library[k].name: state.cached(
                "overview", lambda k=k: overview(library[k]), key=k
            ) for k in keys
        }
        names = list(dict.fromkeys(n for c in columns.values() for n in c))
        shown = pd.DataFrame({
            "measure": names,
            **{
                title: [
                    number(values[n]) if n in values else "Does not apply"
                    for n in names
                ] for title, values in columns.items()
            },
        })
        table(shown, "overview", "comparison")

    spiking = [k for k in keys if library[k].has_spikes
               and library[k].modality != EEG]
    if len(spiking) >= 2:
        with section("Firing rate of each channel"):
            a, b = st.columns(2)
            first = a.selectbox("First recording", spiking,
                                format_func=lambda k: library[k].name)
            second = b.selectbox("Second recording", spiking, 1,
                                 format_func=lambda k: library[k].name)
            if first == second:
                raise ValueError("Choose two different recordings.")
            rates = compare_channel_rates(library[first], library[second])
            top = float(rates[["first_hz", "second_hz"]].max().max()) * 1.05
            figure = go.Figure([
                go.Scatter(x=[0, top], y=[0, top], mode="lines",
                           line={"color": MUTED, "dash": "dash", "width": 1},
                           hoverinfo="skip", showlegend=False),
                go.Scatter(
                    x=rates["first_hz"], y=rates["second_hz"], mode="markers",
                    marker={"size": 9, "color": ACCENT}, showlegend=False,
                    customdata=rates["channel"],
                    hovertemplate="Channel %{customdata}<br>%{x:.2f} and "
                                  "%{y:.2f} Hz<extra></extra>",
                ),
            ])
            chart(style(
                figure, "Channels on the line fire equally in both",
                f"{library[first].name} (Hz)", f"{library[second].name} (Hz)",
                460,
            ), "compare_rates")
            table(rates, "compare_rates", "channel rate comparison")

    signals = {
        name: r for name, r in chosen.items()
        if r.has_signals and not r.missing_samples
    }
    if len(signals) >= 2:
        with section("Power in each band"):
            tables = compare_bands(signals)
            if tables.empty:
                raise ValueError("The recordings share no measurable band.")
            chart(fv.band_bars(
                tables, "recording",
                title="Median share of power over channels",
            ), "compare_bands")
            table(tables, "compare_bands", "band comparison")
    method_note("comparison")
