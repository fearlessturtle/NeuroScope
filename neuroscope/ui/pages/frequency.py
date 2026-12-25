"""Spectra, bands and spectrograms."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neuroscope.core import frequency as fq
from neuroscope.core.pipeline import signal_part, working_channels
from neuroscope.core.recording import Recording
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    need_signal,
    pick_channel,
    pick_channels,
    pick_time,
    section,
    table,
)
from neuroscope.visualization import frequency_visualization as fv
from neuroscope.visualization import signal_visualization as sv


def render(recording: Recording) -> None:
    header(
        "Frequency Analysis",
        "Which rhythms a signal contains, and how they change over time.",
        recording,
    )
    try:
        need_signal(recording)
    except ValueError as error:
        st.info(str(error))
        return
    settings = state.settings()
    part = signal_part(recording, settings.max_signal_s)
    seconds = len(part.signals) / part.sampling_rate_hz
    if part is not recording:
        st.caption(f"Based on the first {seconds:.3g} s of the signal.")
    bands = settings.bands_of(recording.modality)
    channels = working_channels(recording)

    spectrum, power, time = st.tabs(["Spectrum", "Bands", "Spectrogram"])
    with spectrum, section():
        _spectrum(recording, part, bands)
    with power, section():
        summary = state.cached("bands", lambda: fq.frequency_summary(
            part.select(channels).signals, part.sampling_rate_hz, channels,
            bands, settings.resolution_hz,
        ), bands, settings.resolution_hz, settings.max_signal_s)
        st.info(fq.band_note(recording.modality))
        missing = summary["availability"].query("not available")
        for row in missing.itertuples():
            st.caption(f"{row.band} is left out. {row.reason}.")
        if summary["bands"].empty:
            raise ValueError("This recording cannot measure any of the bands.")
        chart(fv.band_heatmap(
            summary["bands"], "Share of power by band and channel"
        ), "band_heatmap")
        chosen = pick_channels(recording, "band_channels", 4, 8)
        chart(fv.band_bars(
            summary["bands"][summary["bands"]["channel"].isin(chosen)]
        ), "band_bars")
        table(summary["bands"], "bands", "band power")
        method_note("bands")
    with time, section():
        _spectrogram(recording)


def _spectrum(recording: Recording, part: Recording, bands: dict) -> None:
    half = part.sampling_rate_hz / 2
    a, b, c = st.columns(3)
    kind = a.radio("Method", ["Welch", "FFT"], horizontal=True)
    step = b.select_slider(
        "Frequency step (Hz)", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
        0.5, disabled=kind == "FFT",
    )
    top = c.number_input("Show up to (Hz)", 1.0, half, min(half, 200.0))
    channels = pick_channels(recording, "spectrum_channels", 4, 8)

    def compute():
        data = part.select(channels).signals
        if kind == "FFT":
            return fq.amplitude_spectrum(data, part.sampling_rate_hz)
        return fq.power_spectral_density(data, part.sampling_rate_hz, step)

    frequencies, values = state.cached(
        "spectrum", compute, kind, step, channels,
        state.settings().max_signal_s,
    )
    units = recording.units
    chart(fv.spectrum(
        frequencies, values, channels,
        "Power spectral density" if kind == "Welch" else "FFT amplitude",
        f"{units}²/Hz" if kind == "Welch" else units, top,
        bands={k: v for k, v in bands.items() if v[0] < top},
    ), "spectrum")
    peaks = fq.dominant_frequency(frequencies, values, None, top)
    chosen = np.isfinite(peaks)
    st.markdown("**Highest point up to %g Hz.** " % top + ", ".join(
        f"channel {ch}: {hz:.2f} Hz"
        for ch, hz, ok in zip(channels, peaks, chosen) if ok
    ))
    st.caption(
        f"Frequency step {frequencies[1]:.3g} Hz. The highest point is a "
        "rhythm only if it stands out from its surroundings."
    )
    import pandas as pd
    output = pd.DataFrame(values, columns=[f"ch{c}" for c in channels])
    output.insert(0, "frequency_hz", frequencies)
    with st.expander("Values"):
        table(output, "spectrum", "spectrum", 1_000)
    method_note("spectrum")


def _spectrogram(recording: Recording) -> None:
    rate = recording.sampling_rate_hz
    a, b, c = st.columns(3)
    with a:
        channel = pick_channel(recording, "spectrogram_channel")
    window = b.select_slider(
        "Window (s)", [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0], 1.0
    )
    top = c.number_input("Show up to (Hz)", 1.0, rate / 2,
                         min(rate / 2, 200.0), key="spectrogram_top")
    start, end = pick_time(recording, "spectrogram_time", 60.0)
    part = recording.select([channel], start, end)
    frequencies, times, power = state.cached(
        "spectrogram", lambda: fq.spectrogram(
            part.signals, rate, window, max_hz=top
        ), channel, window, top, start, end,
    )
    chart(fv.spectrogram(
        frequencies, times + part.signal_start_s, power, channel,
        recording.units,
    ), "spectrogram")
    chart(sv.traces(
        part.times(), part.signals, [channel], part.units, "Signal"
    ), "spectrogram_signal")
    method_note("spectrogram")
