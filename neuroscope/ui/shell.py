"""Navigation, sidebar and page frame."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

import streamlit as st

from neuroscope import __version__
from neuroscope.ui import look, pixel, state
from neuroscope.ui.components import ORIGIN_LOOK, section

# name: (module, icon, needs a recording)
PAGES = {
    "Overview": {
        "The 3D World": ("world", "travel_explore", False),
        "Dashboard": ("dashboard", "dashboard", False),
    },
    "Data": {
        "Data Acquisition": ("acquisition", "sensors", False),
        "Data Export": ("export", "download", True),
    },
    "Analysis": {
        "Signal Analysis": ("signals", "show_chart", True),
        "Frequency Analysis": ("frequency", "equalizer", True),
        "Spike Analysis": ("spikes", "bolt", True),
        "Neural Network Analysis": ("network", "hub", True),
        "3D Neural Visualization": ("space", "view_in_ar", True),
        "Comparison": ("comparison", "compare", False),
    },
    "Learn": {
        "What Everything Means": ("meaning", "lightbulb", False),
        "Guide": ("guide", "school", False),
        "Case Study: Closing Your Eyes": ("case_study", "visibility", False),
        "Teach the Neurons": ("teach", "sports_esports", False),
        "Experiment Builder": ("experiment", "science", False),
    },
    "Neural Learning Lab": {
        "Learning Overview": ("lab_overview", "neurology", False),
        "Pattern Recognition": ("lab_pattern", "pattern", False),
        "Associative Learning": ("lab_associative", "link", False),
        "Habituation": ("lab_habituation", "trending_down", False),
        "Reward-Based Learning": ("lab_reward", "autorenew", False),
        "Neural Synchronization": ("lab_synchronization", "graphic_eq", False),
        "Memory & Retention": ("lab_retention", "history_toggle_off", False),
        "Neural Behavior Lab": ("lab_behavior", "stadia_controller", False),
        "Neurons at the Piano": ("lab_piano", "piano", False),
        "Experiment History": ("lab_history", "history", False),
        "Scientific Documentation": ("lab_docs", "library_books", False),
    },
    "Application": {
        "Methods and Limits": ("methods", "menu_book", False),
        "Settings": ("settings", "settings", False),
    },
}


WORLD = "The 3D World"


def _show(title: str) -> None:
    module, _, needs = next(
        group[title] for group in PAGES.values() if title in group
    )
    recording = state.active()
    if needs and recording is None:
        st.title(title)
        st.info(
            "No recording is loaded. Load a demonstration on the Dashboard, "
            "or open a file under Data Acquisition."
        )
        return
    if title != WORLD:
        st.session_state.last_page = title
    page = import_module(f"neuroscope.ui.pages.{module}")
    with section():
        page.render(recording)


def _page(title: str) -> Callable[[], None]:
    return lambda: _show(title)


def _sidebar() -> None:
    with st.sidebar:
        library = state.library()
        if library:
            st.selectbox(
                "Recording", list(library), key="active",
                format_func=lambda k: "{} {}".format(
                    ORIGIN_LOOK[library[k].origin][0], library[k].name,
                ),
            )
        monitor = state.live_monitor()
        if monitor.status in ("running", "paused", "reconnecting"):
            st.caption(f"Live acquisition: {monitor.status}")
        st.caption(
            f"NeuroScope {__version__}. For research, not for diagnosis or "
            "treatment."
        )


def run(page: str | None = None) -> None:
    """Draw the app. ``page`` shows one page without navigation, for tests."""
    st.set_page_config(
        page_title="NeuroScope", page_icon=look.icon(),
        layout="wide", initial_sidebar_state="expanded",
    )
    state.init()
    look.apply()
    if page is None:
        start = WORLD if state.has_world() else "Dashboard"
        groups = {
            group: [
                st.Page(
                    _page(title), title=title, icon=f":material/{icon}:",
                    url_path=module, default=title == start,
                )
                for title, (module, icon, _) in pages.items()
                if title != WORLD or start == WORLD
            ]
            for group, pages in PAGES.items()
        }
        st.session_state.pages = {
            p.title: p for group in groups.values() for p in group
        }
        current = st.navigation(groups, expanded=True)
    _sidebar()
    for message in st.session_state.messages:
        st.toast(message)
    st.session_state.messages = []
    title = page or current.title
    if title != WORLD and state.pals():
        pixel.show(title)
    if page is None:
        current.run()
    else:
        _show(page)
