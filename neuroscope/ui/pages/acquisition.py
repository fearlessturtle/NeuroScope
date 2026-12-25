"""Live acquisition, file import, synthetic data and public datasets."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import streamlit as st

from neuroscope.core.pipeline import working_channels
from neuroscope.core.recording import MODALITIES, OTHER, Recording
from neuroscope.integrations import datasets, sources
from neuroscope.integrations.base import READY, SIMULATOR
from neuroscope.integrations.live_monitor import (
    ACTIVE,
    calculate_live_channel_rates,
    detect_live_anomalies,
)
from neuroscope.integrations.synthetic import (
    SyntheticStream,
    simulate_spike_events,
    synthetic_eeg,
    synthetic_mea,
)
from neuroscope.core.recording import MEA, SYNTHETIC
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    metrics,
    number,
    origin_banner,
    section,
)
from neuroscope.visualization import signal_visualization as sv
from neuroscope.visualization.electrode_map import create_electrode_map

SOURCES = ("Cortical Labs", "Open Ephys", "Explorepy", "Synthetic")


def render(recording: Recording | None) -> None:
    header(
        "Data Acquisition",
        "Record from a device or simulator, open a file, or generate test "
        "data.", None,
    )
    if state.is_demo():
        st.info(
            "This is the online demo. It works with generated data and keeps "
            "the latest two recordings. Install NeuroScope to open your own "
            "files, connect devices or download datasets."
        )
        with section():
            _synthetic()
        return
    live, files, synthetic, public, status = st.tabs(
        ["Live", "Open a file", "Synthetic", "Public datasets",
         "Source status"]
    )
    with live, section():
        _live()
    with files, section():
        _files()
    with synthetic, section():
        _synthetic()
    with public, section():
        _public()
    with status, section():
        _status()


def _live() -> None:
    monitor = state.live_monitor()
    active = monitor.status in ACTIVE
    left, right = st.columns([1, 2])
    source = left.selectbox("Source", SOURCES, key="live_source",
                            disabled=active)
    factory = None
    with right:
        if source == "Cortical Labs":
            from neuroscope.integrations.cortical_labs.cl_adapter import (
                CorticalLabsStream,
                status,
            )
            found = status()
            (st.success if found.state == READY else st.info)(found.message)
            if found.usable:
                factory = CorticalLabsStream
        elif source == "Open Ephys":
            from neuroscope.integrations.open_ephys.live import (
                OpenEphysStream,
            )
            chosen = st.session_state.open_ephys
            st.info(
                "Add the ZMQ Interface plugin to the Open Ephys GUI and start "
                f"acquisition. NeuroScope connects to {chosen['host']}, port "
                f"{chosen['port']}. Change this in Settings."
            )
            factory = partial(OpenEphysStream, chosen["host"], chosen["port"])
        elif source == "Explorepy":
            from neuroscope.integrations.mentalab.explore_live import (
                ExploreStream,
                status,
            )
            found = status()
            (st.success if found.usable else st.info)(found.message)
            name = st.text_input("Device name", placeholder="Explore_XXXX",
                                 disabled=active)
            interface = st.radio("Connection", ["ble", "usb"], horizontal=True,
                                 disabled=active)
            if found.usable and name.strip():
                factory = partial(ExploreStream, name, interface)
        else:
            channels = st.select_slider("Channels", [8, 16, 32, 64], 64,
                                        key="live_size",
                                        disabled=active)
            factory = partial(SyntheticStream, channels=channels)
    _live_view(factory)


@st.fragment(run_every=1.0)
def _live_view(factory) -> None:
    monitor = state.live_monitor()
    status = monitor.status
    running = status in ACTIVE
    start, pause, stop, save, use = st.columns(5)
    if start.button("Start", type="primary", width="stretch",
                    disabled=running or factory is None):
        try:
            monitor.start(factory)
            st.session_state.live_saved = None
        except RuntimeError as error:
            st.warning(str(error))
        st.rerun()
    if status == "paused":
        if pause.button("Resume", width="stretch"):
            monitor.resume()
            st.rerun(scope="fragment")
    elif pause.button("Pause", width="stretch", disabled=status != "running"):
        monitor.pause()
        st.rerun(scope="fragment")
    if stop.button("Stop", width="stretch", disabled=not running):
        monitor.stop()
        st.rerun()

    snapshot = monitor.snapshot()
    spikes = snapshot["spikes"]
    if save.button("Save session", width="stretch", disabled=spikes.empty,
                   help="Writes CSV and JSON files into the sessions folder."):
        st.session_state.live_saved = monitor.save_session()
    if use.button("Analyse", width="stretch",
                  disabled=snapshot["duration_s"] <= 0,
                  help="Copies the session so far to the analysis pages."):
        with st.spinner("Copying..."):
            state.add(monitor.to_recording())
        st.rerun()

    show = {
        "running": st.success, "error": st.error, "paused": st.warning,
        "reconnecting": st.warning,
    }.get(status, st.info)
    text = {
        "idle": "Not recording. Press Start.",
        "connecting": "Connecting...",
        "running": "Recording.",
        "paused": "Paused. The device keeps running, but nothing is kept.",
        "reconnecting": "The connection was lost. Trying again...",
        "stopping": "Stopping...",
        "stopped": "Stopped.",
        "error": "The recording ended with a problem.",
    }[status]
    show(f"{text} {snapshot['error'] or ''}".strip())
    if st.session_state.get("live_saved"):
        st.caption("Saved: " + ", ".join(
            st.session_state.live_saved.values()
        ))
    info = snapshot["info"]
    if info is None:
        return
    origin_banner(info.origin, info.source)
    now = snapshot["duration_s"]
    metrics({
        "Recorded": number(now, "s"),
        "Lost": f"{snapshot['lost_s']:.2f} s",
        "Spikes": len(spikes),
        "Active channels": spikes["channel"].nunique(),
    })

    recent = monitor.recent_signals(2.0)
    if recent is not None:
        with section():
            shown = st.multiselect(
                "Channels in the signal view", info.channel_ids,
                info.channel_ids[1:7] or info.channel_ids, max_selections=16,
                key="live_channels",
            )
            if shown:
                times, values = recent
                columns = [info.channel_ids.index(c) for c in shown
                           if c in info.channel_ids]
                chart(sv.traces(
                    times, values[:, columns], shown, info.units,
                    "Latest 2 s of signal",
                ), "live_traces")
    if spikes.empty:
        return
    left, right = st.columns(2)
    with left, section():
        chart(sv.raster(
            spikes[spikes["timestamp_s"] >= now - 10],
            title="Spikes, latest 10 s",
        ), "live_raster")
    with right, section():
        if max(info.channel_ids) < 64:
            chart(create_electrode_map(
                calculate_live_channel_rates(spikes, 2.0, now)
            ), "live_map")
            st.caption("Rates over the latest 2 s.")

    with section("Channel detail"):
        left, right = st.columns([1, 2])
        channel = left.selectbox("Channel", info.channel_ids,
                                 key="live_channel")
        mine = spikes[spikes["channel"] == channel]
        left.metric("Rate, latest 2 s", number(
            float((mine["timestamp_s"] >= now - 2).sum() / 2), "Hz"
        ))
        waves = [w for w in snapshot["waveforms"] if w["channel"] == channel]
        with right:
            if waves:
                chart(_waves(waves[-100:], info, channel), "live_waveform")
            else:
                st.caption("No waveform on this channel yet.")

    with section("Rate alert"):
        alert = detect_live_anomalies(spikes, 1.0, now)
        metrics({
            "Population rate": number(alert["rate_hz"], "Hz"),
            "Mean of earlier windows": number(alert["baseline_hz"], "Hz"),
        }, 2)
        if alert["anomaly"]:
            st.warning(
                "The latest second is more than 3 SD above the ten before it."
            )
        elif alert["status"] != "monitoring":
            st.caption("Collecting a baseline...")
        st.caption(
            "A simple statistical rule. Network bursts trigger it, and it is "
            "not a diagnosis."
        )


def _waves(waves, info, channel):
    import numpy as np
    size = min(len(np.ravel(w["samples"])) for w in waves)
    data = np.array([np.ravel(w["samples"])[:size] for w in waves], float)
    return sv.waveform_overlay(
        data, 1000 / info.sampling_rate_hz, channel, info.units
    )


def _files() -> None:
    upload = st.file_uploader("Recording", sources.FILE_TYPES,
                              key="upload")
    path = st.text_input(
        "Or the path of a file or Open Ephys folder on this computer",
        help="Best for large files. Only the chosen time range is read.",
    ).strip().strip('"')

    kind = Path(path).suffix.lower() if path else (
        Path(upload.name).suffix.lower() if upload else ""
    )
    left, middle, right = st.columns(3)
    modality = left.selectbox(
        "Electrodes", [OTHER, *[m for m in MODALITIES if m != OTHER]],
        format_func=MODALITIES.get,
        help="Used when the file does not say. It decides which analyses fit.",
    )
    options = {}
    if kind in (".csv", ".tsv", ".npy", ".npz", ""):
        rate = middle.number_input(
            "Sampling rate (Hz), 0 if stated in the file", 0.0, 1e6, 0.0,
        )
        options["sampling_rate_hz"] = rate or None
        options["units"] = right.selectbox(
            "Voltage unit", ["unknown", "uV", "mV", "V"]
        )
    if kind in (".csv", ".tsv", ""):
        labels = {
            "Detect automatically": "auto", "Spike events": "spike_events",
            "Voltage recording": "continuous",
        }
        options["time_unit"] = left.selectbox(
            "Time unit", ["seconds", "milliseconds", "microseconds", "samples"]
        )
        options["content"] = labels[middle.selectbox(
            "File contains", list(labels),
            help="A table with a voltage, amplitude, signal or value column "
                 "counts as a voltage recording. Choose Spike events for a "
                 "spike list with such a column.",
        )]
    if kind not in (".csv", ".tsv", ".npy", ".npz"):
        options["signal_start_s"] = left.number_input(
            "Read the signal from (s)", 0.0, value=0.0
        )
        options["max_signal_s"] = middle.number_input(
            "Seconds of signal", 1.0, 3600.0, 30.0,
            help="64 channels at 25 kHz take about 6 MB per second.",
        )
        streams = _streams(path)
        if len(streams) > 1:
            options["stream_index"] = right.selectbox(
                "Stream", range(len(streams)), format_func=streams.__getitem__
            )
    if upload is None and not path:
        return
    if st.button("Open", type="primary"):
        with st.spinner("Reading..."):
            try:
                loaded = sources.open_file(
                    path or upload, modality=modality, **options
                )
            except OSError as error:
                raise ValueError(f"The file could not be read: {error}")
        cited = datasets.attribution(path) if path else None
        if cited:
            loaded.source_metadata["dataset"] = cited
        state.add(loaded)
        st.rerun()


def _streams(path: str) -> list[str]:
    try:
        folder = Path(path).expanduser() if path else None
        if folder and (folder.is_dir() or folder.name == "structure.oebin"):
            return sources.list_file_streams(folder)
    except (ValueError, OSError):
        pass    # the same problem is reported when the file is opened
    return []


def _synthetic() -> None:
    st.caption(
        "For learning and testing. The true spikes, bursts and links are "
        "known, so you can check what the analysis finds."
    )
    kind = st.radio(
        "Kind", ["Array with signal", "Spike times only", "Slow rhythms"],
        horizontal=True,
    )
    a, b, c = st.columns(3)
    seed = int(a.number_input("Random seed", 0, 999_999, 42))
    if kind == "Array with signal":
        channels = b.select_slider("Channels", [8, 16, 32, 64], 64)
        longest = state.DEMO_ARRAY_S if state.is_demo() else 60
        seconds = c.slider("Duration (s)", 2, longest, min(20, longest))
        rate = a.slider("Background rate (Hz)", 0.1, 20.0, 2.0)
        burst = b.slider("Network burst every (s), 0 for none", 0.0, 10.0, 3.0)
        stimulus = c.slider("Stimulus every (s), 0 for none", 0.0, 5.0, 0.7)
        noise = a.slider("Noise (uV)", 1.0, 30.0, 5.0)
        mains = b.slider("50 Hz interference (uV)", 0.0, 50.0, 0.0)
        glitches = c.slider("Artifacts", 0, 50, 0)

        def make():
            return synthetic_mea(
                float(seconds), channels,
                sampling_rate_hz=state.array_rate_hz(), rate_hz=rate,
                burst_interval_s=burst or None, noise_uv=noise,
                mains_uv=mains, artifacts=glitches, seed=seed,
                stimulus_interval_s=stimulus or None,
            )
    elif kind == "Spike times only":
        channels = b.slider("Channels", 8, 64, 32, 8)
        seconds = c.slider("Duration (s)", 5, 120, 30)
        rate = a.slider("Mean firing rate (Hz)", 0.1, 20.0, 4.0)

        def make():
            return Recording(
                name="Synthetic spikes", origin=SYNTHETIC, modality=MEA,
                source="NeuroScope synthetic generator",
                spikes=simulate_spike_events(channels, seconds, rate, seed),
                channel_ids=list(range(channels)),
                stated_duration_s=float(seconds),
                source_metadata={"seed": seed},
            )
    else:
        channels = b.slider("Channels", 2, 64, 8)
        seconds = c.slider("Duration (s)", 10, 300, 120)
        rhythm = a.slider("Rhythm (Hz)", 2.0, 40.0, 10.0)
        coupled = b.slider("Channels that share it", 0, channels,
                           min(4, channels))
        lag = c.slider("Delay between them (ms)", 0.0, 50.0, 20.0)

        def make():
            return synthetic_eeg(
                float(seconds), channels, rhythm_hz=rhythm, coupled=coupled,
                lag_ms=lag, seed=seed,
            )
    if st.button("Generate", type="primary"):
        with st.spinner("Generating..."):
            state.add(make())
        st.rerun()


def _public() -> None:
    st.caption(
        "NeuroScope ships no recordings. This list says where public data is, "
        "under which licence, and how to cite it."
    )
    entries = datasets.catalog()
    entry = st.selectbox("Dataset", entries, format_func=lambda d: d.title)
    left, right = st.columns(2)
    left.markdown(
        f"**Source.** [{entry.source}]({entry.url})\n\n"
        f"**Licence.** {entry.license}\n\n**Size.** {entry.size}\n\n"
        f"**Cite as.** {entry.citation}"
    )
    commercial = {True: "Allowed", False: "Not allowed", None: "Not clear"}
    right.markdown(
        f"**Kind.** {MODALITIES.get(entry.modality, entry.modality)}\n\n"
        f"**Sampling rate.** {entry.sampling_rate}\n\n"
        f"**Channels.** {entry.channels}\n\n"
        f"**Commercial use.** {commercial[entry.commercial_use]}\n\n"
        f"{entry.notes}"
    )
    if not entry.can_download:
        st.info("Download this dataset from its source, then open the file.")
        return
    agreed = st.checkbox(
        f"Download one sample file ({entry.sample_bytes / 1e6:.1f} MB) into "
        "the data folder. I have read the licence.",
        key=f"agree_{entry.key}",
    )
    if st.button("Download and open", disabled=not agreed):
        with st.spinner("Downloading..."):
            try:
                path = datasets.download_sample(entry, "data", confirmed=True)
            except OSError as error:
                raise ValueError(f"The download failed: {error}")
            loaded = sources.open_file(path)
        loaded.source_metadata["dataset"] = datasets.attribution(path)
        state.add(loaded)
        st.rerun()


def _status() -> None:
    st.caption("Checked when this page is drawn.")
    for name, found in sources.source_statuses(
        st.session_state.open_ephys["host"]
    ).items():
        icon = {READY: "✓", SIMULATOR: "◈"}.get(found.state, "○")
        with st.container(border=True):
            st.markdown(f"**{icon} {name}** · {found.state}")
            st.caption(found.message)
