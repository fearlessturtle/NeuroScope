"""Colours and layout shared by every chart."""

from __future__ import annotations

import plotly.graph_objects as go

PAGE = "#080D18"
SURFACE = "#0C1424"
GRID = "#1E2A40"
TEXT = "#E8EEF7"
MUTED = "#9AA8BD"

# Order matters: neighbours stay distinct for colour-blind readers. Colours
# are never reused for a ninth series.
SERIES = [
    "#338CED", "#E76624", "#00A888", "#D28E05",
    "#E24D8B", "#0AAC23", "#9887EF", "#EB6263",
]
ACCENT = SERIES[0]

STATUS = {"Good": "#0AAC23", "Check": "#FBB315", "Poor": "#DC3C3D"}
STATUS_ICON = {"Good": "✓", "Check": "!", "Poor": "✕"}

SEQUENTIAL = [
    [0.0, "#10203A"], [0.25, "#0F4A96"], [0.5, "#257DE0"],
    [0.75, "#6AABF1"], [1.0, "#CCE3FD"],
]
# Two hues around a neutral middle, for values with a sign.
DIVERGING = [
    [0.0, "#338CED"], [0.25, "#24578F"], [0.5, "#2B3240"],
    [0.75, "#94403F"], [1.0, "#EB6263"],
]


def style(
    figure: go.Figure,
    title: str = "",
    x: str = "",
    y: str = "",
    height: int = 380,
) -> go.Figure:
    """Apply the common look."""
    named = [
        t for t in figure.data
        if t.name and t.showlegend is not False
    ]
    figure.update_layout(
        title={"text": title, "font": {"size": 15, "color": TEXT}},
        template="plotly_dark",
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        colorway=SERIES,
        font={"color": MUTED, "size": 12},
        margin={"l": 60, "r": 24, "t": 48 if title else 20, "b": 48},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom",
                "x": 1, "xanchor": "right"},
        showlegend=len(named) > 1,
        hoverlabel={"bgcolor": PAGE, "font": {"color": TEXT}},
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    if x:
        figure.update_xaxes(title_text=x)
    if y:
        figure.update_yaxes(title_text=y)
    return figure


def color_for(channel: int, shown: list[int]) -> str:
    """Colour of a channel among those shown. Grey after the eighth."""
    place = shown.index(channel)
    return SERIES[place] if place < len(SERIES) else MUTED
