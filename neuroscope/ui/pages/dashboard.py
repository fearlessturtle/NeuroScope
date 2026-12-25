"""The first page: what is loaded, its quality and its main results."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neuroscope.case_studies import eyes
from neuroscope.core.methods import DISCLAIMER
from neuroscope.core.network_analysis import channel_activity_matrix
from neuroscope.core.pipeline import run_analysis
from neuroscope.core.recording import Recording
from neuroscope.integrations.synthetic import synthetic_eeg, synthetic_mea
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    facts,
    header,
    metrics,
    number,
    section,
)
from neuroscope.ui.scenes import scene, use_scenes
from neuroscope.visualization import frequency_visualization as fv
from neuroscope.visualization import signal_visualization as sv
from neuroscope.visualization.neural_3d import (
    channel_positions,
    electrode_scene,
)
from neuroscope.visualization.scene_data import array_scene, head_scene


def render(recording: Recording | None) -> None:
    header(
        "NeuroScope",
        "Acquisition, analysis and visualization of neural recordings.",
        recording,
    )
    if recording is None:
        _welcome()
        return

    result = state.cached(
        "analysis", lambda: run_analysis(recording, state.settings()),
        state.settings(),
    )
    with section():
        metrics({
            "Duration": number(recording.duration_s, "s"),
            "Channels": recording.channel_count,
            "Sampling rate": facts(recording)["Sampling rate"],
            **{
                k: v for k, v in result.values.items()
                if k not in ("Analysed signal (s)", "Connectivity measure")
            },
        })
    for warning in recording.warnings:
        st.warning(warning)

    left, right = st.columns(2)
    spikes = result.tables.get("spikes")
    if spikes is not None:
        with left, section():
            chart(sv.raster(
                spikes, result.tables.get("network_bursts")
            ), "dashboard_raster")
        with right, section():
            rates = result.tables["firing_rates"]
            matrix = result.tables.get("connectivity")
            shown = {
                "recording": result.recording,
                "values": dict(zip(rates["channel"], rates["mean_rate_hz"])),
                "label": "Rate (Hz)", "title": "Firing rate on the array",
            }
            scene(
                array_scene(**shown, replay=True), "dashboard_3d", 430,
                lambda: electrode_scene(**shown, height=430),
            )
            if use_scenes():
                st.caption("Height is the mean rate. Flashes replay the "
                           "recorded spikes at their own times.")
            if matrix is not None:
                st.caption(
                    "Open 3D Neural Visualization for connectivity and "
                    "activity over time."
                )
        activity = channel_activity_matrix(
            spikes, state.settings().bin_width_s, recording.start_s,
            None if recording.duration_is_estimated else recording.duration_s,
        ).sum(axis=1)
        with section():
            chart(sv.line(
                activity.index.to_numpy(),
                activity.to_numpy() / state.settings().bin_width_s,
                "Population firing rate", "Time (s)", "Spikes per second",
            ), "dashboard_population")
    elif recording.has_signals:
        with left, section():
            part = recording.select(result.channels[:8]) if (
                recording.channel_count > 8
            ) else recording
            chart(sv.traces(
                part.times(), part.signals, part.channel_ids, part.units
            ), "dashboard_traces")
        with right, section():
            if result.spectrum is not None:
                frequencies, power = result.spectrum
                chart(fv.spectrum(
                    frequencies, np.median(power, axis=1)[:, None],
                    [result.channels[0]], "Power spectrum, median of channels",
                    f"{recording.units}²/Hz",
                ), "dashboard_spectrum")

    quality = result.tables.get("channel_quality")
    if quality is not None:
        left, right = st.columns(2)
        with left, section():
            chart(sv.quality_grid(
                quality, channel_positions(recording)[0]
            ), "dashboard_quality")
        with right, section("Channels to check"):
            flagged = quality[quality["quality"] != "Good"]
            if flagged.empty:
                st.success("No channel was flagged.")
            else:
                st.dataframe(
                    flagged[["channel", "quality", "reason"]],
                    hide_index=True, width="stretch",
                )
    if result.skipped:
        with st.expander("Not analysed"):
            for part, reason in result.skipped.items():
                st.markdown(f"**{part}.** {reason}")
    with st.expander("Recording details"):
        for label, value in facts(recording).items():
            st.markdown(f"**{label}.** {value}")
        st.json({
            k: v for k, v in recording.source_metadata.items()
            if isinstance(v, (str, int, float, dict, list))
        }, expanded=False)


def example_array(include_signals: bool = True) -> Recording:
    """The demonstration of the Dashboard, the Guide and the 3D world."""
    return synthetic_mea(
        float(state.DEMO_ARRAY_S if state.is_demo() else 20),
        sampling_rate_hz=state.array_rate_hz(), stimulus_interval_s=0.7,
        include_signals=include_signals,
    )


def load_array() -> None:
    with st.spinner("Generating..."):
        state.add(example_array())


def _welcome() -> None:
    if use_scenes():
        found = eyes.published()
        values = found["electrode_db"]
        scene(head_scene(
            values, {n: eyes.head_position(n) for n in values},
            found["people"], eyes.ELECTRODES,
        ), "welcome", 470)
        st.caption(
            "Median rise at each electrode, from the "
            f"[{eyes.DATASET['title']}]({eyes.DATASET['page']}), "
            f"[{eyes.DATASET['license']}]({eyes.DATASET['license_url']}). "
            "The movement between open and closed is only a transition."
        )
    st.markdown(
        "No recording is loaded. Start with a demonstration, or open **Data "
        "Acquisition** to load a file or connect a device."
    )
    left, middle, right = st.columns(3)
    with left.container(border=True):
        st.markdown("**Micro-electrode array**")
        st.caption(
            f"64 channels at {state.array_rate_hz() / 1000:g} kHz with "
            "spikes, network bursts and stimuli."
        )
        if st.button("Load synthetic array", type="primary", width="stretch"):
            load_array()
            st.rerun()
    with middle.container(border=True):
        st.markdown("**Slow rhythms**")
        st.caption(
            "8 channels at 250 Hz. Four share a 10 Hz rhythm with a delay."
        )
        if st.button("Load synthetic rhythms", width="stretch"):
            state.add(synthetic_eeg(120.0, lag_ms=20.0))
            st.rerun()
    with right.container(border=True):
        st.markdown("**Your own data**")
        st.caption(
            "CSV, NumPy, EDF, CL1 HDF5, Open Ephys or a live device."
        )
        if st.button("Open Data Acquisition", width="stretch"):
            st.switch_page(st.session_state.pages["Data Acquisition"])
    st.caption("New here? The **Guide** has three things to try, and "
               "**Case Study: Closing Your Eyes** shows a result from real "
               "recordings.")
    st.caption("The demonstrations are generated on this computer. "
               "They are not biological.")
    st.info(DISCLAIMER)
