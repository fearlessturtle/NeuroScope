"""The 3D world: fly through the laboratory and enter every page from there."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import streamlit as st

from neuroscope.case_studies import eyes
from neuroscope.core.pipeline import run_analysis
from neuroscope.core.recording import ORIGINS, Recording
from neuroscope.integrations.synthetic import synthetic_eeg
from neuroscope.ui import explain, state
from neuroscope.ui.components import ORIGIN_LOOK, header
from neuroscope.ui.drawings import picture
from neuroscope.ui.pages.dashboard import example_array, load_array
from neuroscope.ui.pages.teach import first_lesson
from neuroscope.ui.scenes import world
from neuroscope.visualization import world_data

FULL = """<style>
.st-key-world iframe {
    position: fixed; inset: 0; width: 100vw !important;
    height: 100dvh !important; z-index: 1000000; border: 0;
}
.stApp { overflow: hidden; }
</style>"""


@st.cache_data(show_spinner=False)
def _example(demo: bool) -> dict[str, Any]:
    """
    The world without a recording. It shows the example array.

    The signal is left out, because the spikes are the same without it.
    """
    return _parts(run_analysis(example_array(include_signals=False)))


def _parts(result) -> dict[str, Any]:
    """Everything in the world that depends on the recording."""
    recording = result.recording
    traces = recording if recording.has_signals else synthetic_eeg(2.0)
    return {
        "array": world_data.array_part(result),
        "network": world_data.network_part(result),
        "traces": world_data.traces_part(traces),
    }


def _of(recording: Recording) -> dict[str, Any]:
    settings = state.settings()

    def parts() -> dict[str, Any]:
        if not recording.has_spikes:
            return _parts(state.cached(
                "analysis", lambda: run_analysis(recording, settings),
                settings,
            ))
        found = _parts(run_analysis(
            world_data.spikes_only(recording), settings
        ))
        if recording.has_signals:
            found["traces"] = world_data.traces_part(recording)
        return found

    return state.cached("world", parts, settings)


def _texts(recording: Recording | None) -> dict[str, Any]:
    places = [asdict(p) for p in explain.PLACES]
    for place in places:
        if place["title"] == "Signal Analysis":
            place["model"] = (
                "The first two seconds of this recording. Each line is one "
                "channel."
                if recording is not None and recording.has_signals else
                "Two seconds of synthetic slow waves, made by NeuroScope. "
                "The array example shows its spikes only, so these lines "
                "belong to another example."
            )
    array = asdict(explain.ARRAY)
    if recording is not None and not recording.has_spikes:
        array["what"] = (
            "Every gold disc is an electrode. The light column above it shows "
            "how strong its signal is."
        )
        array["careful"] = (
            "The electrodes stand in a grid unless the file says where they "
            "really were."
        )
    return {
        "places": places, "array_place": array, "cat": explain.CAT,
        "in_short": explain.IN_SHORT, "why": explain.WHY,
        "exhibition": explain.EXHIBITION,
        "basics": [{**asdict(step), "picture": picture(step.drawing)}
                   for step in explain.BASICS],
        "charts": [asdict(chart) for chart in explain.CHARTS],
        "colors": explain.COLORS, "origins": explain.ORIGINS,
        "words": explain.WORDS, "questions": explain.QUESTIONS,
    }


def render(recording: Recording | None) -> None:
    if st.session_state.get("no_webgl"):
        _without()
        return
    if recording is None:
        parts, origin = _example(state.is_demo()), "synthetic"
        name = "Example array"
    else:
        parts, origin, name = _of(recording), recording.origin, recording.name
    icon, label, color = ORIGIN_LOOK[origin]
    found = eyes.published()
    data = {
        **parts, **_texts(recording),
        "origin": {"icon": icon, "label": label, "color": color,
                   "text": ORIGINS[origin], "name": name},
        "study": world_data.study_part(
            found, {n: eyes.head_position(n) for n in found["electrode_db"]},
            eyes.ELECTRODES,
        ),
        "lesson": world_data.lesson_part(first_lesson()),
        "at": st.session_state.get("last_page"),
    }
    st.html(FULL)
    with st.container(key="world"):
        answer = world(data)
    if answer == "no-webgl":
        st.session_state.no_webgl = True
        st.rerun()
    if answer and answer["id"] != st.session_state.get("world_answer"):
        st.session_state.world_answer = answer["id"]
        _open(answer["go"], recording)


def _open(title: str, recording: Recording | None) -> None:
    from neuroscope.ui.shell import PAGES

    needs = {t: p[2] for group in PAGES.values() for t, p in group.items()}
    if title not in needs:
        return
    if needs[title] and recording is None:
        load_array()
    pages = st.session_state.get("pages")
    if pages:
        st.switch_page(pages[title])


def _without() -> None:
    header(
        "NeuroScope", "Acquisition, analysis and visualization of neural "
        "recordings.", None,
    )
    st.info(
        "This browser cannot draw the 3D world, because WebGL is off. "
        "Everything else works. The menu on the left has all pages."
    )
    st.markdown(explain.IN_SHORT)
    pages = st.session_state.get("pages")
    if pages:
        st.page_link(pages["Dashboard"], label="Open the Dashboard")
        st.page_link(pages["What Everything Means"],
                     label="Read what everything means")
