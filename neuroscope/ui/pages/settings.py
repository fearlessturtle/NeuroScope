"""Defaults used by every page, and the recordings in memory."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from neuroscope import __version__
from neuroscope.core.frequency import BANDS
from neuroscope.core.methods import DISCLAIMER
from neuroscope.core.pipeline import SIGNAL_MEASURES, SPIKE_MEASURES
from neuroscope.core.pipeline import AnalysisSettings
from neuroscope.core.recording import Recording
from neuroscope.ui import state
from neuroscope.ui.components import header, section


def render(recording: Recording | None) -> None:
    header("Settings", "Defaults for this session.", None)
    analysis, appearance, devices, memory, about = st.tabs(
        ["Analysis", "Appearance", "Devices", "Recordings", "About"]
    )
    with appearance, section():
        _appearance()
    with analysis, section():
        _analysis()
    with devices, section():
        if state.is_demo():
            raise ValueError("The online demo connects to no devices.")
        chosen = st.session_state.open_ephys
        host = st.text_input("Open Ephys computer", chosen["host"])
        port = st.number_input("Open Ephys data port", 1, 65535,
                               chosen["port"])
        st.session_state.open_ephys = {"host": host.strip() or "localhost",
                                       "port": int(port)}
        st.caption(
            "Explorepy needs its own Python. Set NEUROSCOPE_EXPLOREPY_PYTHON "
            "to it before you start the app. See docs/DATA_SOURCES.md."
        )
    with memory, section():
        _memory()
    with about:
        st.markdown(f"**NeuroScope {__version__}**")
        st.info(DISCLAIMER)
        st.caption(
            "3D drawing by "
            "[three.js](https://threejs.org), MIT. "
            "See docs/CREDITS.md for the rest."
        )


def _appearance() -> None:
    looks = {
        "Laboratory, blue on black": "lab",
        "Green, as in 6.0": "living",
        "Blue, as in 5.2": "modern", "Classic, as in 5.1": "classic",
    }
    chosen = st.radio(
        "Look", list(looks), list(looks.values()).index(state.look()),
        key="look_choice",
        help="All of them show the same results.",
    )
    motion = st.toggle(
        "Let 3D scenes move by themselves", state.motion(),
        disabled=looks[chosen] == "classic", key="motion_choice",
    )
    pals = st.toggle(
        "Nova and Pixel the cat on every page", state.pals(),
        key="pals_choice",
        help="Pixel explains what is on the screen when you click the cat.",
    )
    if (looks[chosen], motion, pals) != (
        state.look(), state.motion(), state.pals()
    ):
        st.session_state.look = looks[chosen]
        st.session_state.motion = motion
        st.session_state.pals = pals
        st.rerun()
    st.caption(
        "Lasts until you reload the page. To begin with an older look every "
        "time, set NEUROSCOPE_LOOK to living, modern or classic before you "
        "start the app. The last two open on the Dashboard."
    )
    if st.session_state.get("no_webgl"):
        st.info("This browser cannot draw the 3D scenes (WebGL is off), so "
                "the classic 3D charts are shown.")


def _analysis() -> None:
    now = state.settings()
    with st.form("settings_form"):
        a, b, c = st.columns(3)
        mains = a.radio("Mains frequency (Hz)", [50.0, 60.0],
                        int(now.mains_hz == 60.0), horizontal=True,
                        help="60 Hz in North America and parts of Asia, "
                             "50 Hz in most other places.")
        length = b.number_input("Most signal to analyse (s)", 1.0, 600.0,
                                now.max_signal_s)
        step = c.number_input("Frequency step (Hz)", 0.05, 50.0,
                              now.resolution_hz)
        threshold = a.number_input("Spike threshold (x noise SD)", 2.0, 20.0,
                                   now.spike_threshold_sd)
        polarities = ["negative", "positive", "both"]
        polarity = b.selectbox("Spike peaks", polarities,
                               polarities.index(now.spike_polarity))
        width = c.number_input("Bin width (ms)", 1.0, 10_000.0,
                               now.bin_width_s * 1000)
        methods = ["MaxInterval", "Fixed interval"]
        burst = a.selectbox("Channel bursts", methods,
                            methods.index(now.burst_method))
        spikes = b.selectbox("Spike connectivity", SPIKE_MEASURES,
                             SPIKE_MEASURES.index(now.spike_measure))
        signal = c.selectbox("Signal connectivity", SIGNAL_MEASURES,
                             SIGNAL_MEASURES.index(now.signal_measure))
        window = a.number_input("STTC window (ms)", 1.0, 1000.0,
                                now.sttc_window_ms)
        edge = b.number_input("Link threshold", 0.0, 1.0, now.edge_threshold)
        own = st.checkbox("Use my own frequency bands", bool(now.bands),
                          help="Otherwise the bands depend on the electrodes.")
        edited = st.data_editor(
            pd.DataFrame([
                {"band": n, "low_hz": lo, "high_hz": hi}
                for n, (lo, hi) in (now.bands or BANDS).items()
            ]), num_rows="dynamic", hide_index=True, key="band_editor",
        )
        if st.form_submit_button("Save settings", type="primary"):
            bands = _bands(edited) if own else None
            st.session_state.settings = replace(
                now, mains_hz=mains, max_signal_s=length, resolution_hz=step,
                spike_threshold_sd=threshold, spike_polarity=polarity,
                bin_width_s=width / 1000, burst_method=burst,
                spike_measure=spikes, signal_measure=signal,
                sttc_window_ms=window, edge_threshold=edge, bands=bands,
            )
            state.notify("Settings saved.")
            st.rerun()
    if st.button("Back to the defaults"):
        st.session_state.settings = AnalysisSettings()
        state.notify("The defaults are back.")
        st.rerun()


def _bands(table: pd.DataFrame) -> dict[str, tuple[float, float]]:
    rows = table.dropna()
    bands = {
        str(r.band).strip(): (float(r.low_hz), float(r.high_hz))
        for r in rows.itertuples() if str(r.band).strip()
    }
    if not bands:
        raise ValueError("Enter at least one band.")
    for name, (low, high) in bands.items():
        if not 0 < low < high:
            raise ValueError(f"{name}: the low edge must be above 0 and below "
                             "the high edge.")
    return bands


def _memory() -> None:
    if not state.library():
        st.info("No recording is loaded.")
        return
    for key, recording in list(state.library().items()):
        a, b = st.columns([4, 1])
        size = recording.signals.nbytes / 1e6 if recording.has_signals else 0
        a.markdown(f"**{recording.name}**")
        a.caption(f"{recording.origin}, {recording.duration_s:.1f} s, "
                  f"{recording.channel_count} channels, {size:.0f} MB")
        if b.button("Remove", key=f"remove_{key}", width="stretch"):
            state.remove(key)
            st.rerun()
    st.caption("Removing a recording from memory does not delete its file.")
