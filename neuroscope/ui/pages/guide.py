"""Who NeuroScope is for, and three things to try in a few minutes."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.methods import DISCLAIMER
from neuroscope.core.recording import Recording
from neuroscope.ui import state
from neuroscope.ui.components import header, section
from neuroscope.ui.pages.dashboard import load_array

STEPS = {
    "See an analysis on data with known answers": [
        "Press **Load the example array** below. It makes 64 channels of "
        "synthetic activity whose spikes, bursts and groups are known.",
        "The **Dashboard** opens with the main results, the quality of every "
        "channel, and a raster of all spikes.",
        "**Spike Analysis** shows rates, intervals and bursts. Under "
        "*Response to events*, every fourth channel answers the stimuli, "
        "which is how the data was made.",
        "**Neural Network Analysis** should find two groups of channels. "
        "They are the two halves that take turns bursting.",
        "**Data Export** gives a PDF report and a zip with every table, "
        "figure and setting.",
    ],
    "Read a real recording and get a known result": [
        "Open **Case Study: Closing Your Eyes**. It compares one minute of "
        "EEG with the eyes open against one with them closed, in 30 people.",
        "Alpha power rose in all of them. This is a well-known effect, so it "
        "shows that the analysis gets a known result right.",
        "The page says what was fixed before the results were seen, and what "
        "the study cannot show.",
        "On your own computer you can repeat the measurement for any of the "
        "109 people, and open their recordings on the analysis pages.",
    ],
    "Design a closed-loop experiment": [
        "Open **Experiment Builder** and use the first example.",
        "The rule reads: when channel 27 fires, stimulate channel 45. Press "
        "**Run experiment**.",
        "The result compares the closed loop with a control that gets the "
        "same number of pulses at random times.",
        "Change the rule, for example to three spikes on four channels, and "
        "run it again.",
        "**Program for the CL API** downloads the same rule as Python that "
        "uses only Cortical Labs' documented calls.",
    ],
}


def render(recording: Recording | None) -> None:
    header(
        "Guide",
        "What NeuroScope is for, and what to try first.", None,
    )
    st.markdown(
        "NeuroScope opens neural recordings from several devices, analyses "
        "them in the same way, and says beside every result what it assumes "
        "and cannot show. It is for anyone working with electrode "
        "recordings: a culture on a micro-electrode array, an implanted "
        "probe, or scalp EEG."
    )
    st.markdown(
        "**You need no hardware.** The app generates the example data, "
        "and the case study uses a public recording. Every page "
        "and every export says whether data is synthetic, simulated, "
        "recorded or of unknown origin."
    )
    if state.is_demo():
        st.info(
            "This is the online demo. It works with generated data and the "
            "finished case study. Install NeuroScope on your own computer to "
            "open files, connect devices or download datasets."
        )

    with section("Three things to try"):
        for number, (title, steps) in enumerate(STEPS.items(), 1):
            with st.expander(f"{number}. {title}", expanded=number == 1):
                for step in steps:
                    st.markdown(f"- {step}")
                if number == 1:
                    if st.button("Load the example array", type="primary"):
                        load_array()
                        _go("Dashboard")
                elif number == 2:
                    if st.button("Open the case study"):
                        _go("Case Study: Closing Your Eyes")
                elif st.button("Open the experiment builder"):
                    _go("Experiment Builder")

    with section("What is where"):
        st.markdown(
            "| Page | Use it for |\n|---|---|\n"
            "| **Dashboard** | The main results of the open recording |\n"
            "| **Data Acquisition** | Devices, files, generated data, and a "
            "catalogue of public datasets |\n"
            "| **Signal Analysis** | Filters, references, artifacts, and the "
            "quality of each channel |\n"
            "| **Frequency Analysis** | Spectra, bands and spectrograms |\n"
            "| **Spike Analysis** | Detection, rates, bursts, waveforms, and "
            "responses to events |\n"
            "| **Neural Network Analysis** | Which channels act together, "
            "network bursts, and patterns over time |\n"
            "| **3D Neural Visualization** | Activity and links on the "
            "electrode array |\n"
            "| **Comparison** | Up to 8 recordings side by side |\n"
            "| **Data Export** | CSV, JSON, NumPy, PNG, PDF and a zip |\n"
            "| **Methods and Limits** | The basis and limits of every "
            "method |"
        )
        st.caption(
            "A method that does not suit a recording is switched off with an "
            "explanation. Scalp EEG, for example, has no spike analysis."
        )

    if not state.is_demo():
        _own_data()
    st.info(DISCLAIMER)


def _own_data() -> None:
    with section("Your own data"):
        st.markdown(
            "Open **Data Acquisition** for CSV, NumPy, EDF, CL1 HDF5 and "
            "Open Ephys folders, or connect a device. A table needs a column "
            "for each channel, or the columns `timestamp_s` and `channel` "
            "for spikes. Enter the path instead of uploading for large "
            "files."
        )
        st.code(
            "# One report per file, without the app\n"
            "python -m neuroscope report recording.h5 -o reports\n\n"
            "# Which devices and packages are available\n"
            "python -m neuroscope sources",
            language="bash",
        )


def _go(title: str) -> None:
    pages = st.session_state.get("pages")
    if pages:
        st.switch_page(pages[title])
    st.rerun()
