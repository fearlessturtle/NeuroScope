"""
The look of the app. Only colours, type and spacing: no page depends on it.

``LAB`` is blue on black, ``LIVING`` green, ``MODERN`` blue and ``CLASSIC`` plain.
Settings, Appearance switches between them, and NEUROSCOPE_LOOK sets the
first one.
"""

from __future__ import annotations

import re
from base64 import b64encode
from functools import cache
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from neuroscope.ui import state

FONTS = Path(__file__).with_name("scenes") / "web" / "fonts"

ORIGIN = """
.ns-origin {
    display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center;
    border: 1px solid #1E2A40; border-left: 4px solid var(--mark);
    background: #0C1424; border-radius: 6px; padding: 8px 14px;
    margin: 2px 0 14px; font-size: 0.88rem; color: #9AA8BD;
}
.ns-origin b { color: #E8EEF7; letter-spacing: 0.04em; }
.ns-origin i { color: var(--mark); font-style: normal; }
"""

CLASSIC = """
[data-testid="stMetric"] {
    background: #0C1424; border: 1px solid #1E2A40;
    border-radius: 8px; padding: 12px 16px;
}
[data-testid="stMetricValue"] { font-size: 1.5rem; }
.block-container { padding-top: 3rem; max-width: 1500px; }
""" + ORIGIN

MODERN = ORIGIN + """
:root {
    --ns-line: #1C2A44; --ns-panel: #0A1222; --ns-blue: #338CED;
    --ns-light: #CCE3FD; --ns-quiet: #A3B2C9;
    --ns-display: "Oxanium", "Source Sans", sans-serif;
    --ns-mono: "JetBrains Mono", ui-monospace, monospace;
}
.stApp {
    background:
        radial-gradient(900px 480px at 78% -140px, rgba(37,125,224,0.20), transparent 70%),
        linear-gradient(rgba(106,171,241,0.035) 1px, transparent 1px) 0 0 / 100% 44px,
        linear-gradient(90deg, rgba(106,171,241,0.035) 1px, transparent 1px) 0 0 / 44px 100%,
        #060A13;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.6rem; max-width: 1540px; }

/* Type */
.stApp h1, .stApp h2, .stApp h3 { font-family: var(--ns-display); }
.stApp h1 { font-weight: 600; font-size: 2.6rem; letter-spacing: -0.012em; text-wrap: balance; }
.stApp h2, .stApp h3 { font-weight: 600; letter-spacing: 0; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {
    color: var(--ns-quiet); opacity: 1;
}
.stApp [data-testid="stCaptionContainer"] a { color: #8FC1F5; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1426, #070C17 60%);
    border-right: 1px solid var(--ns-line);
}
[data-testid="stNavSectionHeader"] { font-family: var(--ns-display); color: #8FA3C2; }
[data-testid="stSidebarNavLink"] { border-radius: 7px; border: 1px solid transparent; }
[data-testid="stSidebarNavLink"]:hover { background: rgba(51,140,237,0.10); }
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: linear-gradient(90deg, rgba(51,140,237,0.30), rgba(51,140,237,0.06));
    border-color: rgba(51,140,237,0.45);
}

/* Numbers */
[data-testid="stMetric"] {
    background: linear-gradient(160deg, #0F1B33, var(--ns-panel) 70%);
    border: 1px solid var(--ns-line); border-radius: 10px; padding: 14px 16px;
}
[data-testid="stMetricLabel"] { color: var(--ns-quiet); }
[data-testid="stMetricValue"] {
    font-family: var(--ns-mono); font-weight: 500; font-size: 1.3rem;
    letter-spacing: -0.045em; color: var(--ns-light);
}
[data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] * {
    white-space: normal; overflow: visible;
}

/* Panels */
[data-testid="stPlotlyChart"] {
    background: var(--ns-panel); border: 1px solid var(--ns-line);
    border-radius: 12px; overflow: hidden;
}
[data-testid="stExpander"] details {
    background: rgba(10,18,34,0.72); border-color: var(--ns-line); border-radius: 10px;
}
[data-testid="stForm"], [data-testid="stFileUploaderDropzone"] {
    background: rgba(10,18,34,0.72); border-color: var(--ns-line); border-radius: 12px;
}
.ns-origin { background: rgba(10,18,34,0.85); border-radius: 8px; }
.ns-origin b { font-family: var(--ns-mono); font-weight: 600; }

/* Controls */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: #1F6FCB; border: 1px solid #4C9DF0; color: #FFFFFF; font-weight: 600;
    box-shadow: 0 0 22px rgba(51,140,237,0.30);
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: #2A7BDA; box-shadow: 0 0 30px rgba(51,140,237,0.50);
}
[data-testid="stBaseButton-secondary"] { background: rgba(15,27,51,0.80); border-color: #263A5C; }
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--ns-blue); color: #FFFFFF; }
[data-testid="stTab"] p { font-family: var(--ns-display); font-size: 0.98rem; }

/* The name above the pages */
[data-testid="stSidebarHeader"]::before {
    content: "NeuroScope"; flex: 1; padding-left: 42px; line-height: 32px;
    font: 600 1.2rem/32px var(--ns-display); color: #E8EEF7;
    background: var(--ns-mark) left center / 30px 30px no-repeat;
}
"""

MARK = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    + "".join(
        f'<circle cx="{4 + 8 * x}" cy="{4 + 8 * y}" '
        f'r="{3.4 if on == "1" else 1.6}" '
        f'fill="{"#6AABF1" if on == "1" else "#2F578F"}"/>'
        for y, row in enumerate(("0010", "0110", "1101", "1000"))
        for x, on in enumerate(row)
    ) + "</svg>"
)


GREENS = {
    "#338CED": "#0FA986", "#257DE0": "#12A583", "#6AABF1": "#5EDDB8",
    "#CCE3FD": "#D6FFF1", "#8FC1F5": "#7FE8CC", "#0F4A96": "#0B6150",
    "#1F6FCB": "#0C8468", "#2A7BDA": "#0F9A7A", "#4C9DF0": "#2BC49C",
    "#2F578F": "#17735F", "#10203A": "#0A2C26", "#E76624": "#C95BD6",
    "#00A888": "#338CED", "#E8EEF7": "#E4FFF7", "#9AA8BD": "#9CC7BC",
    "#A3B2C9": "#A8D6CA", "#8FA3C2": "#86B8AB", "#1E2A40": "#16382F",
    "#1C2A44": "#14463B", "#263A5C": "#1C5A4C", "#0C1424": "#061A17",
    "#0A1222": "#051714", "#0F1B33": "#0A2B26", "#0A1426": "#06201C",
    "#070C17": "#030F0D", "#060A13": "#020C0B", "#080D18": "#04110F",
    "51,140,237": "31,196,152", "37,125,224": "18,165,131",
    "106,171,241": "94,221,184", "10,18,34": "5,23,20",
    "15,27,51": "10,43,38",
}


def _swap(text: str, colors: dict[str, str]) -> str:
    """Swap every colour once, whatever the order."""
    return re.sub("|".join(colors), lambda m: colors[m[0]], text)


LIVING = _swap(MODERN, GREENS) + """
.stApp { background:
    radial-gradient(1000px 520px at 82% -160px, rgba(31,196,152,0.17), transparent 70%),
    radial-gradient(900px 620px at 8% 108%, rgba(165,92,255,0.13), transparent 70%),
    linear-gradient(rgba(94,221,184,0.03) 1px, transparent 1px) 0 0 / 100% 44px,
    linear-gradient(90deg, rgba(94,221,184,0.03) 1px, transparent 1px) 0 0 / 44px 100%,
    #020C0B;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
    background: rgba(165,92,255,0.12); color: #DCCBFF;
}
"""


STEEL = {
    "#1E2A40": "#222B38", "#1C2A44": "#232D3B", "#263A5C": "#334155",
    "#0C1424": "#0B0E13", "#0A1222": "#0A0D12", "#0F1B33": "#141A23",
    "#0A1426": "#0D1117", "#070C17": "#07090D", "#060A13": "#05070A",
    "#080D18": "#07090D", "#8FA3C2": "#8B98AB", "#A3B2C9": "#A9B6C8",
    "#9AA8BD": "#A0ACBC", "#E8EEF7": "#E6EDF7", "#10203A": "#141C28",
    "10,18,34": "11,14,19", "15,27,51": "20,26,35",
}

LAB = _swap(MODERN, STEEL) + """
:root { --ns-display: "JetBrains Mono", ui-monospace, monospace; }
.stApp { background:
    linear-gradient(90deg, rgba(51,140,237,0.5), transparent 34%) 0 0 / 100% 1px no-repeat,
    linear-gradient(rgba(139,152,171,0.045) 1px, transparent 1px) 0 0 / 100% 40px,
    linear-gradient(90deg, rgba(139,152,171,0.045) 1px, transparent 1px) 0 0 / 40px 100%,
    #05070A;
}

/* Everything in the type of code */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp td, .stApp th,
.stApp button, .stApp summary, [data-testid="stSidebarNavLink"] span:not([data-testid="stIconMaterial"]),
[data-baseweb="select"] div, [data-baseweb="popover"] li, .ns-origin, .ns-origin span {
    font-family: var(--ns-mono);
}
.stApp p, .stApp li, .stApp label, .stApp td, .stApp th { font-size: 0.9rem; line-height: 1.65; }
[data-testid="stSidebarNavLink"] span { font-size: 0.82rem; letter-spacing: -0.02em; }
.stApp h1 { font-size: 2.1rem; letter-spacing: -0.05em; }
.stApp h2 { font-size: 1.45rem; letter-spacing: -0.04em; }
.stApp h3 { font-size: 1.18rem; letter-spacing: -0.03em; }
.stApp h4 { font-family: var(--ns-mono); font-weight: 500; font-size: 1.02rem; line-height: 1.65; letter-spacing: 0; }
.stApp h1::before { content: "> "; color: var(--ns-blue); }
.stApp h2::before, .stApp h3::before { content: "// "; color: var(--ns-blue); }
[data-testid="stNavSectionHeader"]::before { content: "# "; color: var(--ns-blue); }
[data-testid="stTab"] p { font-size: 0.86rem; }
[data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] details, .ns-origin,
[data-testid="stForm"], [data-testid="stFileUploaderDropzone"], [data-testid="stSidebarNavLink"], .stApp button { border-radius: 3px; }
"""


# Replaces the theme in .streamlit/config.toml, which belongs to ``lab``.

def _theme(page: str, side: str, line: str, accent: str, turn: int) -> str:
    return f"""
.stApp {{ background-color: {page}; }}
[data-testid="stSidebar"] {{ background-color: {side}; }}
[data-testid="stSidebar"], [data-testid="stSidebar"] hr {{ border-color: {line}; }}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] button,
[data-testid="stTextInputRootElement"] {{ background-color: {side}; border-color: {line}; }}
[data-baseweb="tag"], .react-aria-SelectionIndicator {{ background-color: {accent} !important; }}
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p {{ color: {accent} !important; }}
[data-testid="stSlider"], [data-testid="stCheckbox"] label > :first-child,
[data-testid="stRadio"] label > :first-child {{ filter: hue-rotate({turn}deg); }}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{ background-color: {accent}; border-color: {accent}; }}
[data-testid="stBaseButton-secondary"] {{ background-color: {page}; border-color: {line}; }}
"""


BLUES = _theme("#080D18", "#111B2E", "#1E2A40", "#338CED", 0)
CLASSIC = BLUES + CLASSIC
MODERN = BLUES + MODERN
LIVING = _theme("#04110F", "#0A2521", "#16443A", "#12A583", -48) + LIVING
SHEETS = {"lab": LAB, "living": LIVING, "modern": MODERN, "classic": CLASSIC}
SWAPS = {"lab": STEEL, "living": GREENS}


@cache
def _faces() -> str:
    """The fonts inside the page, so that they load without internet."""
    return "".join(
        f'@font-face {{ font-family: "{name}"; font-weight: {weights}; '
        "src: url(data:font/woff2;base64,"
        f'{b64encode((FONTS / file).read_bytes()).decode()}) '
        'format("woff2"); }\n'
        for name, file, weights in (
            ("Oxanium", "oxanium.woff2", "200 800"),
            ("JetBrains Mono", "jetbrains-mono.woff2", "100 800"),
        )
    )


def icon() -> str:
    return _swap(MARK, GREENS) if state.look() == "living" else MARK


def apply() -> None:
    """Style the page. Call once, before anything is drawn."""
    if state.classic_look():
        st.html(f"<style>{CLASSIC}</style>")
        return
    mark = b64encode(icon().encode()).decode()
    st.html(
        f"<style>{_faces()}{SHEETS[state.look()]}"
        f":root {{ --ns-mark: url(data:image/svg+xml;base64,{mark}); }}"
        "</style>"
    )


def dress(figure: go.Figure) -> Any:
    """Fit a chart into the page. Its data stays as it is."""
    look = state.look()
    if look == "classic":
        return figure
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title_font_family="Oxanium, sans-serif", title_pad_l=12,
    )
    if look == "lab":
        figure.update_layout(
            font_family="JetBrains Mono, monospace",
            title_font_family="JetBrains Mono, monospace",
        )
    swap = SWAPS.get(look)
    return _recolor(figure.to_dict(), swap) if swap else figure


def _recolor(part: Any, swap: dict[str, str]) -> Any:
    """
    Swap the colours in a figure.

    Scales from blue to red stay, because the texts name their colours, and
    so do links that are drawn in them.
    """
    if isinstance(part, str):
        return swap.get(part, part)
    if isinstance(part, dict):
        if part.get("name") in ("Positive", "Negative"):
            return part
        return {k: _recolor(v, swap) for k, v in part.items()}
    if isinstance(part, (list, tuple)):
        scale = [p[1] for p in part if isinstance(p, (list, tuple))
                 and len(p) == 2]
        if len(scale) == len(part) and "#EB6263" in scale:
            return part
        return [_recolor(p, swap) for p in part]
    return part
