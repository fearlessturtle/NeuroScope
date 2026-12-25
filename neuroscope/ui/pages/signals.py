"""View, clean and rate continuous signals."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neuroscope.core.cleaning import CleaningSteps, clean
from neuroscope.core.pipeline import signal_part
from neuroscope.core.quality import quality_table
from neuroscope.core.recording import EEG, Recording
from neuroscope.core.signal_processing import detect_artifacts
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    metrics,
    need_signal,
    pick_channel,
    pick_channels,
    pick_time,
    section,
    table,
)
from neuroscope.visualization import signal_visualization as sv
from neuroscope.visualization.neural_3d import channel_positions


def render(recording: Recording) -> None:
    header(
        "Signal Analysis",
        "Look at the raw signal, clean it, and rate every channel.", recording,
    )
    if not recording.has_signals:
        st.info(
            "This recording holds spike times without a voltage signal. "
            "Single waveforms, if any, are under Spike Analysis."
        )
        return
    view, cleaning, quality, artifacts = st.tabs(
        ["Signal", "Clean", "Quality", "Artifacts"]
    )
    with view, section():
        channels = pick_channels(recording, "view_channels")
        start, end = pick_time(recording, "view_time", 2.0)
        part = recording.select(channels, start, end)
        chart(sv.traces(
            part.times(), part.signals, channels, part.units
        ), "signal_view")
        st.caption(
            "Long stretches are drawn by their lowest and highest values, so "
            "no spike is hidden."
        )
    with cleaning, section():
        _clean(recording)
    with quality, section():
        _quality(recording)
    with artifacts, section():
        _artifacts(recording)


def _clean(recording: Recording) -> None:
    st.caption(
        "Steps run in the order shown. The result becomes a new recording and "
        "the original stays as it is."
    )
    rate = recording.sampling_rate_hz
    half = rate / 2
    a, b, c = st.columns(3)
    none = "Leave as is"

    def choice(place, label, options, **more):
        value = place.selectbox(label, [none, *options], **more)
        return None if value == none else value

    fill = None
    if recording.missing_samples:
        fill = a.number_input("Fill gaps up to (ms), 0 for none", 0.0, 1000.0,
                              10.0) or None
    remove = choice(a, "Replace artifacts by", ["interpolate", "median"])
    threshold = b.slider("Artifact threshold (robust SD)", 3.0, 20.0, 6.0,
                         disabled=remove is None)
    baseline = choice(c, "Remove baseline", ["median", "mean", "linear"])
    reference = choice(a, "Subtract common reference", ["median", "mean"])
    mains = state.settings().mains_hz
    notch = b.checkbox(f"Notch at {mains:g} Hz", disabled=mains * 1.05 >= half)
    harmonics = c.slider("Notch frequencies (with harmonics)", 1,
                         max(2, min(8, int(half / mains / 1.05))), 1,
                         disabled=not notch)
    kind = choice(a, "Filter", ["bandpass", "lowpass", "highpass"])
    slow = recording.modality == EEG or rate < 2_000
    low = b.number_input(
        "Low cutoff (Hz)", 0.01, half * 0.98, min(1.0, half / 10)
        if slow else 300.0, disabled=kind in (None, "lowpass"),
    )
    high = c.number_input(
        "High cutoff (Hz)", 0.02, half * 0.99,
        min(45.0, half * 0.9) if slow else min(3000.0, half * 0.9),
        disabled=kind in (None, "highpass"),
    )
    order = a.select_slider("Filter order", [1, 2, 3, 4, 5, 6, 8], 4,
                            disabled=kind is None)
    target = b.number_input(
        "Lower the sampling rate to (Hz), 0 to keep", 0.0, rate, 0.0,
        help="Rounded so that the rate is divided by a whole number.",
    )
    scale = choice(c, "Normalize", ["zscore", "robust", "minmax"])
    steps = CleaningSteps(
        fill_gaps_ms=fill, remove_artifacts=remove,
        artifact_threshold_sd=threshold, baseline=baseline,
        reference=reference, notch_hz=mains if notch else None,
        notch_harmonics=harmonics, filter_kind=kind,
        low_hz=low if kind in ("bandpass", "highpass") else None,
        high_hz=high if kind in ("bandpass", "lowpass") else None,
        order=order, target_rate_hz=target or None, normalize=scale,
    )
    method_note("filtering", "reference", "artifacts", "normalization")
    if not steps.any:
        st.info("Choose at least one step.")
        return

    done = state.cached("clean", lambda: clean(recording, steps), steps)
    st.markdown("**Applied.** " + "; ".join(
        done.history[len(recording.history):]
    ))
    left, right = st.columns([1, 2])
    with left:
        channel = pick_channel(recording, "clean_channel")
    with right:
        start, end = pick_time(recording, "clean_time", 2.0)
    before = recording.select([channel], start, end)
    after = done.select([channel], start, end)
    first, _ = sv.before_after(
        before.times(), before.signals[:, 0], before.signals[:, 0],
        channel, before.units,
    )
    _, second = sv.before_after(
        after.times(), after.signals[:, 0], after.signals[:, 0], channel,
        after.units,
    )
    chart(first, "clean_before")
    chart(second, "clean_after")
    if st.button("Keep as a new recording", type="primary"):
        done.name = f"{recording.name}, cleaned"
        state.add(done)
        st.rerun()


def _quality(recording: Recording) -> None:
    need_signal(recording)
    settings = state.settings()
    part = signal_part(recording, settings.max_signal_s)
    result = state.cached("quality", lambda: quality_table(
        part.signals, part.sampling_rate_hz, part.channel_ids,
        settings.mains_hz, keep_spikes=recording.modality != EEG,
        spikes=recording.spikes if recording.has_spikes else None,
    ), settings.mains_hz, settings.max_signal_s)
    counts = result["quality"].value_counts()
    metrics({
        "Good": int(counts.get("Good", 0)), "Check": int(counts.get("Check", 0)),
        "Poor": int(counts.get("Poor", 0)),
        f"Median noise ({recording.units})": float(
            result["noise_level"].median()
        ),
    })
    left, right = st.columns(2)
    with left:
        chart(sv.quality_grid(result, channel_positions(recording)[0]),
              "quality_grid")
    with right:
        labels = {
            "rms": f"RMS ({recording.units})",
            "noise_level": f"Noise level ({recording.units})",
            "signal_to_noise_db": "Signal-to-noise (dB)",
            "peak_to_peak": f"Peak-to-peak ({recording.units})",
            "peak_amplitude": f"Largest amplitude ({recording.units})",
            "mains_ratio": "Mains ratio",
            "artifact_percent": "Artifacts (%)",
        }
        if "spike_snr" in result:
            labels["spike_snr"] = "Spike SNR"
        measure = st.selectbox("Compare channels by", list(labels),
                               format_func=labels.get)
        chart(sv.bars(result, "channel", measure, labels[measure], "Channel",
                      labels[measure], 380), "quality_bars")
    table(result, "quality", "channel quality")
    method_note("quality")


def _artifacts(recording: Recording) -> None:
    need_signal(recording)
    threshold = st.slider("Threshold (robust SD)", 3.0, 20.0, 6.0,
                          key="artifact_threshold")
    part = signal_part(recording, state.settings().max_signal_s)
    found = state.cached("artifacts", lambda: detect_artifacts(
        part.signals, part.sampling_rate_hz, part.channel_ids, threshold,
        keep_spikes=recording.modality != EEG, start_s=float(part.times()[0]),
    ), threshold, state.settings().max_signal_s)
    per_channel = found.per_channel(part.channel_ids)
    metrics({
        "Artifacts": len(found.table),
        "Channels with artifacts": int(
            (per_channel["artifact_count"] > 0).sum()
        ),
        "Marked samples": f"{100 * found.mask.mean():.3f} %",
    }, 3)
    chart(sv.bars(per_channel, "channel", "artifact_percent",
                  "Artifacts by channel", "Channel", "Marked samples (%)"),
          "artifact_bars")
    if len(found.table):
        channel = pick_channel(
            recording, "artifact_channel",
            sorted(int(c) for c in found.table["channel"].unique()),
        )
        column = part.channel_ids.index(channel)
        where = found.table[found.table["channel"] == channel]
        middle = float(where["start_s"].iloc[0])
        times = part.times()
        near = np.abs(times - middle) <= 0.5
        chart(sv.traces(
            times[near], part.signals[near][:, [column]], [channel],
            part.units, f"First artifact on channel {channel}",
            found.mask[near][:, [column]],
        ), "artifact_view")
    table(found.table, "artifacts", "artifacts")
    method_note("artifacts")
