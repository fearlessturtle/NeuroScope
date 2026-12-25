"""Spike detection, rates, intervals, bursts, waveforms and responses."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from neuroscope.core import spike_analysis as sa
from neuroscope.core.pipeline import (
    channel_bursts,
    signal_part,
    working_channels,
)
from neuroscope.core.recording import Recording
from neuroscope.core.stimulus import (
    merge_events,
    peristimulus_histogram,
    stimulus_response,
    usable_events,
)
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    metrics,
    number,
    pick_channel,
    pick_channels,
    section,
    spikes_apply,
    table,
)
from neuroscope.visualization import signal_visualization as sv
from neuroscope.visualization.electrode_map import create_channel_timeline


def render(recording: Recording) -> None:
    header(
        "Spike Analysis",
        "Find spikes and describe when and how often channels fire.",
        recording,
    )
    if not spikes_apply(recording):
        return
    if not recording.has_spikes:
        with section("Detect spikes"):
            _detect(recording)
        return
    if recording.duration_s <= 0:
        st.info("All spikes share one time, so rates cannot be measured.")
        return
    names = ["Activity", "Intervals", "Bursts", "Waveforms",
             "Response to events", "Detect again"]
    tabs = st.tabs(names)
    for tab, show in zip(tabs, (
        _activity, _intervals, _bursts, _waveforms, _events, _detect,
    )):
        with tab, section():
            show(recording)


def _detect(recording: Recording) -> None:
    if not recording.has_signals:
        raise ValueError(
            "Detection needs a voltage signal. This recording holds spike "
            "times only."
        )
    if not recording.can_resolve_spikes:
        raise ValueError(
            "Spikes last about a millisecond, so detection needs at least "
            f"10,000 Hz. This recording has {recording.sampling_rate_hz:g} Hz."
        )
    settings = state.settings()
    a, b, c = st.columns(3)
    threshold = a.slider("Threshold (x noise SD)", 3.0, 10.0,
                         settings.spike_threshold_sd, 0.5)
    options = ["negative", "positive", "both"]
    polarity = b.selectbox("Peaks", options,
                           options.index(settings.spike_polarity))
    refractory = c.slider("Refractory time (ms)", 0.5, 5.0, 1.0, 0.5)
    if st.button("Detect spikes", type="primary"):
        part = signal_part(recording, settings.max_signal_s)
        channels = working_channels(part)
        with st.spinner("Detecting..."):
            found, waveforms = sa.detect_spikes(
                part.select(channels).signals, part.sampling_rate_hz,
                channels, threshold, polarity, refractory,
                start_s=float(part.times()[0]),
            )
        if found.empty:
            raise ValueError("No spike crossed the threshold.")
        new = replace(
            part, spikes=found, waveforms=waveforms,
            name=f"{recording.name}, detected spikes",
            warnings=list(part.warnings),
            history=part.history + [
                f"spikes detected at {threshold:g} x noise ({polarity}, "
                f"refractory {refractory:g} ms)"
            ],
        )
        state.add(new, f"{len(found):,} spikes found on "
                       f"{found['channel'].nunique()} channels.")
        st.rerun()
    if recording.has_spikes:
        st.caption("Makes a new recording. The present spikes stay as they "
                   "are.")
    method_note("spike_detection")


def _activity(recording: Recording) -> None:
    spikes, length = recording.spikes, recording.duration_s
    summary = sa.firing_rate_summary(spikes, length)
    metrics({
        "Spikes": summary["event_count"],
        "Active channels": summary["active_channels"],
        "Population rate": number(summary["mean_rate_hz"], "Hz"),
        "Rate per active channel": number(
            summary["mean_rate_hz"] / summary["active_channels"], "Hz"
        ),
    })
    chart(sv.raster(spikes), "spike_raster")
    rates = state.cached(
        "rates", lambda: sa.firing_rate_statistics(spikes, length)
    )
    chart(sv.bars(rates, "channel", "mean_rate_hz", "Firing rate by channel",
                  "Channel", "Rate (Hz)"), "spike_rates")
    with section("One channel over time"):
        channel = pick_channel(
            recording, "timeline_channel",
            sorted(int(c) for c in spikes["channel"].unique()),
        )
        start = min(recording.start_s, float(spikes["timestamp_s"].min()))
        chart(create_channel_timeline(
            spikes, channel, start, start + length, 60
        ), "spike_timeline")
    with section("Instantaneous rate"):
        chosen = pick_channels(recording, "instant_channels", 3, 8)
        instant = sa.instantaneous_firing_rate(spikes)
        instant = instant[instant["channel"].isin(chosen)]
        if instant.empty:
            raise ValueError("These channels have fewer than 2 spikes.")
        chart(sv.lines_by_channel(
            instant, "timestamp_s", "instantaneous_rate_hz",
            "1 / interval to the previous spike", "Time (s)", "Rate (Hz)",
        ), "instant_rate")
        table(instant, "instant", "instantaneous rates", 500)


def _intervals(recording: Recording) -> None:
    spikes = recording.spikes
    intervals = state.cached("isi", lambda: sa.calculate_isi(spikes))
    if intervals.empty:
        raise ValueError("At least 2 spikes on one channel are needed.")
    rates = sa.firing_rate_statistics(spikes, recording.duration_s)
    variation = sa.local_variation(spikes)
    metrics({
        "Median interval": number(float(intervals["isi_ms"].median()), "ms"),
        "Intervals": len(intervals),
        "Median CV": number(float(rates["cv_isi"].median())),
        "Median LvR": number(float(variation["lvr"].median())),
    })
    chart(sv.histogram(
        intervals["isi_ms"].to_numpy(), "Inter-spike intervals",
        "Interval (ms)", log=True,
    ), "isi_histogram")
    joined = rates.merge(variation, on="channel", how="left")
    chart(sv.bars(joined, "channel", "cv_isi", "Irregularity of intervals",
                  "Channel", "CV"), "isi_cv")
    table(joined, "rates", "firing statistics")
    with section("Change of intervals over the recording"):
        adaptation = sa.spike_frequency_adaptation(spikes)
        if not adaptation.empty:
            chart(sv.bars(
                adaptation, "channel", "adaptation_index",
                "Positive: firing slowed down", "Channel", "Index",
            ), "adaptation")
        table(adaptation, "adaptation", "spike frequency adaptation")
    with st.expander("All intervals"):
        table(intervals, "isi", "inter-spike intervals", 500)
    method_note("firing")


def _bursts(recording: Recording) -> None:
    settings = state.settings()
    a, b, c = st.columns(3)
    options = ["MaxInterval", "Fixed interval"]
    method = a.selectbox("Method", options,
                         options.index(settings.burst_method))
    isi = b.slider("Longest interval in a burst (ms)", 5.0, 500.0,
                   settings.burst_isi_ms, 5.0,
                   disabled=method == "MaxInterval")
    fewest = c.slider("Fewest spikes in a burst", 3, 20,
                      settings.burst_min_spikes)
    chosen = replace(settings, burst_method=method, burst_isi_ms=isi,
                     burst_min_spikes=fewest)
    bursts = state.cached(
        "bursts", lambda: channel_bursts(recording.spikes, chosen),
        method, isi, fewest,
    )
    if bursts.empty:
        raise ValueError("No bursts were found with these settings.")
    summary = sa.burst_statistics(recording.spikes, bursts=bursts)
    share = 100 * bursts["spike_count"].sum() / len(recording.spikes)
    metrics({
        "Bursts": len(bursts),
        "Channels with bursts": len(summary),
        "Median duration": number(float(bursts["duration_ms"].median()), "ms"),
        "Spikes in bursts": f"{share:.0f} %",
    })
    chart(sv.bars(summary, "channel", "burst_count", "Bursts by channel",
                  "Channel", "Bursts"), "burst_bars")
    table(summary, "burst_summary", "burst statistics")
    with st.expander("Every burst"):
        table(bursts, "bursts", "bursts")
    method_note("bursts")


def _waveforms(recording: Recording) -> None:
    if not recording.waveforms:
        raise ValueError(
            "This recording has no waveforms. They come with CL1 data, or "
            "from spike detection in a voltage signal."
        )
    channels = sorted({int(w["channel"]) for w in recording.waveforms})
    channel = pick_channel(recording, "waveform_channel", channels)
    waves = [
        np.ravel(w["samples"]).astype(float) for w in recording.waveforms
        if w["channel"] == channel
    ]
    size = min(len(w) for w in waves)
    data = np.array([w[:size] for w in waves])
    rate = recording.sampling_rate_hz
    chart(sv.waveform_overlay(
        data, 1000 / rate if rate else 1.0, channel,
        recording.units if recording.has_signals else "recorded scale",
    ), "waveforms")
    if not rate:
        st.caption("The sampling rate is not stated, so 1 ms stands for 1 "
                   "sample.")
    features = state.cached(
        "features", lambda: sa.waveform_features(recording.waveforms)
    )
    table(features, "features", "waveform features", 1_000)
    st.caption(
        "Waveforms of one channel can come from several cells. NeuroScope "
        "does not sort them."
    )


def _events(recording: Recording) -> None:
    events = recording.events
    if events is None or events.empty:
        raise ValueError(
            "This recording holds no stimuli or events. CL1 files, Open Ephys "
            "digital inputs and Explore markers bring them along."
        )
    kinds = sorted(events["event"].astype(str).unique())
    a, b, c, d = st.columns(4)
    kind = a.selectbox("Event", kinds)
    before = b.slider("Before (ms)", 20, 1000, 200, 10)
    after = c.slider("After (ms)", 20, 1000, 200, 10)
    blank = d.slider("Leave out after event (ms)", 0.0, 20.0, 5.0,
                     help="Hides the electrical artifact of a stimulus.")
    chosen = events[events["event"].astype(str) == kind]
    gap = a.number_input(
        "Join events closer than (ms)", 0.0, 1000.0, 20.0,
        help="A train of pulses, or pulses on several electrodes, then "
             "counts as one event.",
    )
    times = merge_events(chosen["timestamp_s"].to_numpy(), gap / 1000)
    usable = usable_events(
        times, recording.start_s, recording.start_s + recording.duration_s,
        before / 1000, after / 1000,
    )
    metrics({"Events": len(times), "With a full window": len(usable)}, 4)
    channels = working_channels(recording)
    response = stimulus_response(
        recording.spikes, usable, channels, before / 1000, after / 1000, blank
    )
    histogram, _ = peristimulus_histogram(
        recording.spikes, usable, before / 1000, after / 1000, 5.0
    )
    figure = sv.line(
        histogram["time_ms"], histogram["rate_hz"],
        "Population rate around the event", "Time from event (ms)",
        "Spikes per second",
    )
    figure.add_vline(x=0, line_dash="dash", line_color="#9AA8BD")
    chart(figure, "event_histogram")
    chart(sv.bars(
        response, "channel", "change_hz", "Change in rate after the event",
        "Channel", "Change (Hz)",
    ), "event_change")
    table(response.sort_values("z_score", ascending=False,
                               ignore_index=True),
          "response", "event response")
    if len(usable) > 1 and np.median(np.diff(usable)) < (before + after) / 1e3:
        st.warning(
            "Windows of neighbouring events overlap, so the time before an "
            "event holds the response to the last one."
        )
    method_note("stimulus")
