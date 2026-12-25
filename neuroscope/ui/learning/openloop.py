"""The page of an experiment with a fixed protocol. Five of the six use it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import streamlit as st

from neuroscope.core.connectivity import build_graph
from neuroscope.core.network_analysis import channel_correlation_matrix
from neuroscope.integrations.cortical_labs import learning_run
from neuroscope.integrations.cortical_labs.recording_file import (
    open_cl1_file,
)
from neuroscope.learning import engine
from neuroscope.learning.culture import CultureSettings
from neuroscope.learning.experiments.base import CONTROL, TREATED
from neuroscope.learning.metrics import SYNC_BIN_S, usable_part
from neuroscope.learning.program import as_script, program_name
from neuroscope.learning.protocol import PROBE, Protocol
from neuroscope.learning.recorded import align
from neuroscope.learning.responses import extract
from neuroscope.learning.sessions import Session
from neuroscope.ui import state
from neuroscope.ui.components import chart, header, section, table
from neuroscope.ui.learning import common
from neuroscope.ui.scenes import scene
from neuroscope.visualization import learning as charts
from neuroscope.visualization.neural_3d import electrode_scene
from neuroscope.visualization.scene_data import array_scene, spike_replay

RESULT, EACH, PLACES, SPACE, NUMBERS, DEVICE, SAVE = (
    "Result", "Every response", "Electrodes", "3D network", "Numbers",
    "Cortical Labs", "Save",
)
LINKS = 0.15        # weakest correlation that is drawn as a link
MAX_H5_MB = 400


def page(key: str, purpose: str, result: Callable[[Session], None]) -> None:
    """``result`` draws what is special about this experiment."""
    experiment = engine.EXPERIMENTS[key]
    common.collect()
    header(common.PAGE_OF[key], experiment.question, None)
    st.markdown(purpose)
    common.about(experiment)
    with section("Set it up"):
        _setup(key, experiment)
    busy = common.running(key)
    with section("What came out"):
        session = common.choose_session(key)
        if session is None:
            st.caption("Run the experiment to see a result." if not busy
                       else "The result will appear here.")
            return
        common.show_verdict(session)
        view = st.radio(
            "View", [RESULT, EACH, PLACES, SPACE, NUMBERS, DEVICE, SAVE],
            horizontal=True, label_visibility="collapsed",
            key=f"lab_{key}_view")
        with section():
            {RESULT: result, EACH: _each, PLACES: _places, SPACE: _space,
             NUMBERS: _numbers, DEVICE: _device,
             SAVE: common.show_save}[view](session)


def _setup(key: str, experiment: Any) -> None:
    chosen = common.settings_form(experiment.settings, key)
    cultures, seed = common.group_form(key)
    culture = common.culture_form(key)
    settings = experiment.settings(**chosen)
    engine.prepare(key, settings)
    protocols = experiment.protocols(settings, seed)
    protocol = protocols[TREATED]
    with st.expander("What one culture goes through", expanded=True):
        used = {t.stimulus for t in protocol.trials}
        chart(charts.protocol_chart(protocol), f"lab_{key}_protocol")
        chart(charts.stimulus_pictures(
            {n: s for n, s in protocol.stimuli.items() if n in used}
        ), f"lab_{key}_stimuli")
        st.caption(
            f"The treated group. One culture takes "
            f"{protocol.duration_s / 60:.0f} minutes and gets "
            f"{len(protocol.trials):,} stimuli. Blue electrodes get pulses, "
            "and numbers say after how many milliseconds. The grey band is "
            "the training."
        )
    if st.button("Run the experiment", type="primary", key=f"lab_{key}_run",
                 disabled=common.job() is not None):
        common.start(experiment.title, key, lambda p: engine.run(
            key, settings, cultures, seed, culture, p))


def _need_spikes(session: Session) -> None:
    if not engine.can_repeat(session):
        raise ValueError(
            "This session was made from recordings. Its spikes are in the "
            "recording files and not in the session. Open one of them under "
            "Data Acquisition to look at its electrodes.")


def _each(session: Session) -> None:
    protocols = engine.protocols_of(session)
    trials = session.tables.get("trials")
    if trials is None:
        raise ValueError("This experiment is measured without stimuli.")
    group = st.radio("Group", [g for g in protocols
                               if g in set(trials["group"])],
                     horizontal=True, format_func=str.capitalize,
                     key="lab_each_group")
    part = trials[trials["group"] == group]
    what = {
        "evoked": ("Evoked spikes", "spikes"),
        "latency_ms": ("Latency of the answers", "ms"),
        "answering": ("Electrodes that answered", "electrodes"),
        "rate_before_hz": ("Rate just before each stimulus", "Hz"),
    }
    value = st.selectbox("Measure", list(what),
                         format_func=lambda v: what[v][0],
                         key="lab_each_measure")
    chart(charts.response_course(
        part, protocols[group], value,
        f"{what[value][0]}, mean over cultures", what[value][1],
    ), "lab_each_chart")
    common.show_definitions(("Evoked spikes", "Response latency",
                             "Answering electrodes"))
    _need_spikes(session)
    st.markdown("**One electrode, trial by trial**")
    a, b, c = st.columns(3)
    used = list(dict.fromkeys(part["stimulus"]))
    stimulus = a.selectbox("Stimulus", used, key="lab_raster_stimulus")
    number = b.number_input("Culture", 1, session.cultures, 1,
                            key="lab_raster_culture") - 1
    protocol, recording = common.example(session, group, int(number))
    electrodes = list(usable_part(recording).channel_ids)
    near = protocol.stimuli[stimulus].channels[0]
    electrode = c.selectbox("Electrode", electrodes, electrodes.index(near),
                            key=f"lab_raster_electrode_{stimulus}")
    chart(charts.raster(recording, protocol, stimulus, electrode),
          "lab_raster")


def _probe_phases(protocol: Protocol) -> list[str]:
    """Phases to compare: tests, or the rests of an unstimulated measure."""
    probes = [p.name for p in protocol.phases if p.kind == PROBE]
    return probes or [protocol.phases[0].name, protocol.phases[-1].name]


def _by_electrode(session: Session, group: str, number: int, phase: str,
                  stimulus: str) -> dict[int, float]:
    """Mean spikes after a stimulus, or the rate where there is none."""
    protocol, recording = common.example(session, group, number)
    if stimulus:
        responses = common.remember(
            "responses", lambda: extract(recording, protocol),
            session.key, group, number)
        return common.mean_by_electrode(responses.channels, responses.by_channel(
            responses.of(phase=phase, stimulus=stimulus)))
    span = protocol.phase(phase)
    spikes = usable_part(recording)
    counts = spikes.spikes.loc[spikes.spikes["timestamp_s"].between(
        span.start_s, span.end_s, "left"), "channel"].value_counts()
    return {c: float(counts.get(c, 0)) / span.length_s
            for c in spikes.channel_ids}


def _places(session: Session) -> None:
    _need_spikes(session)
    group, number = common.pick_culture(session, "places")
    protocol = engine.protocols_of(session)[group]
    phases = _probe_phases(protocol)
    used = list(dict.fromkeys(
        t.stimulus for t in protocol.trials if t.phase in phases))
    a, b, c = st.columns(3)
    first = a.selectbox("From", phases, 0, key="lab_places_from")
    last = b.selectbox("To", phases, len(phases) - 1, key="lab_places_to")
    stimulus = c.selectbox("After the stimulus", used,
                           key="lab_places_stimulus") if used else ""
    unit = "spikes" if stimulus else "Hz"
    values = [_by_electrode(session, group, number, p, stimulus)
              for p in (first, last)]
    top = max(max(v.values()) for v in values) or 1.0
    marked = protocol.stimuli[stimulus].channels if stimulus else ()
    left, right = st.columns(2)
    for column, phase, found in zip((left, right), (first, last), values):
        with column:
            chart(charts.array_values(found, phase.capitalize(), unit,
                                      limit=top, marked=marked),
                  f"lab_places_{'first' if column is left else 'last'}")
    chart(charts.array_values(
        {c: values[1][c] - values[0][c] for c in values[0]},
        f"Change from {first} to {last}", unit, signed=True, marked=marked,
    ), "lab_places_change")
    st.caption(
        ("Mean spikes after the stimulus on every electrode. A star marks "
         "stimulated electrodes. " if used else
         "Spikes per second on every electrode. ")
        + "This is one culture, so look at the comparison of the groups "
          "before you conclude anything. Electrodes without a colour are "
          "ground or reference."
    )


def _space(session: Session) -> None:
    _need_spikes(session)
    group, number = common.pick_culture(session, "space")
    protocol, recording = common.example(session, group, number)
    names = [p.name for p in protocol.phases if p.length_s >= 5]
    phase = st.select_slider("Part of the experiment", names, names[-1],
                             key=f"lab_space_{session.experiment}_phase")
    span = protocol.phase(phase)
    shown = usable_part(recording)
    values = _by_electrode(session, group, number, phase, "")
    top = max(max(_by_electrode(session, group, number, n, "").values())
              for n in names)
    part = shown.spikes[shown.spikes["timestamp_s"].between(
        span.start_s, span.end_s, "left")]
    matrix = channel_correlation_matrix(part, SYNC_BIN_S, span.start_s,
                                        span.length_s)
    graph = build_graph(matrix, LINKS)
    data = array_scene(shown, values, "Rate (Hz)", graph, maximum=top,
                       title=f"{phase.capitalize()}, {group}")
    data["replay"] = spike_replay(
        shown, list(shown.channel_ids), span.start_s, 20.0,
        np.array([p[0] for p in protocol.pulses()]))
    scene(data, "lab", 620, lambda: electrode_scene(
        shown, values, "Rate (Hz)", graph, maximum=top))
    st.caption(
        f"Height and colour show the rate during this part, on one scale for "
        f"all parts. {graph.number_of_edges():,} pairs of electrodes have a "
        f"correlation of at least {LINKS:g} and are linked. Pulses to several "
        "electrodes make them fire together, so links during stimulation "
        "also show the stimulus. Links are statistical, not synapses. "
        "The replay plays the first 20 seconds."
    )


def _numbers(session: Session) -> None:
    common.show_tests(session)
    common.show_tables(session, ("correlations", "spectrum"))
    common.show_definitions()
    if engine.can_repeat(session):
        common.show_signals(session, TREATED, 0)


def _device(session: Session) -> None:
    experiment = engine.EXPERIMENTS[session.experiment]
    protocols = engine.protocols_of(session)
    st.markdown(
        "**Simulator mode** is what you see on this page. **Hardware mode** "
        "means files: NeuroScope writes the protocol as a program for the CL "
        "API and analyses the recordings that such a program makes. "
        "**NeuroScope itself never stimulates a device.**"
    )
    st.warning(
        "The programs stop when they find a physical CL1 and have never run "
        "on one. Before anyone removes that check, the protocol, its currents "
        "and its length must be reviewed by the people responsible for the "
        "culture, following the documentation of Cortical Labs."
    )
    st.markdown("**1. The protocol as a program**")
    for column, (group, protocol) in zip(st.columns(2), protocols.items()):
        text = as_script(protocol, experiment.title)
        column.download_button(
            f"Download the {group} program", text,
            program_name(session.experiment, protocol), "text/x-python",
            key=f"lab_program_{group}_{session.key}", on_click="ignore")
    if state.is_demo():
        st.caption("Running it and opening recordings need NeuroScope on your "
                   "own computer.")
        return
    st.markdown("**2. Try it in the simulator of cl-sdk**")
    st.caption(
        "Runs the same programs through the CL API, with NeuroScope's "
        "simulated culture in place of the random spikes of cl-sdk. Pulses, "
        "spikes and files then go the whole way that they would on a device."
    )
    if not learning_run.simulator_available():
        st.info("The Cortical Labs SDK is not installed. Run 'pip install "
                "cl-sdk' to use its simulator.")
    else:
        count = st.slider("Cultures in each group, through the simulator",
                          2, 10, 6, key="lab_device_count")
        if st.button("Run through the CL API", key="lab_device_run",
                     disabled=common.job() is not None):
            culture = CultureSettings(**session.culture)
            common.start(f"{experiment.title} in the CL simulator",
                         session.experiment,
                         lambda p: through_simulator(
                             session, culture, count, p))
    st.markdown("**3. Analyse recordings of these programs**")
    st.caption(
        "One .h5 file for each culture, treated and control. The pulses in "
        "each file are checked against the protocol of the session above, so "
        "choose the session whose programs were used."
    )
    files = st.file_uploader("Recordings (.h5)", ["h5"], key="lab_h5",
                             accept_multiple_files=True)
    if files and st.button("Analyse these recordings", key="lab_h5_run",
                           disabled=common.job() is not None):
        if sum(f.size for f in files) > MAX_H5_MB * 1e6:
            raise ValueError(f"Use at most {MAX_H5_MB} MB at once.")
        with st.spinner("Reading..."):
            found = from_files(session, files)
        common.keep(found)
        st.rerun()


def through_simulator(
    session: Session, culture: CultureSettings, count: int,
    progress: Callable[[float], None],
) -> Session:
    """The experiment of a session again, by way of the CL API."""
    title = engine.EXPERIMENTS[session.experiment].title
    protocols = engine.protocols_of(session)
    runs = []
    for group, protocol in protocols.items():
        for number in range(count):
            # Independent cultures, as they would be on a device.
            seed = engine.culture_seed(
                session.seed, number + (count if group == CONTROL else 0))
            recording = learning_run.record_in_simulator(
                protocol, culture, seed, title)
            runs.append((align(recording, protocol), recording))
            progress(len(runs) / (len(protocols) * count))
    return engine.analyse(session.experiment, engine.settings_of(session),
                          runs, session.seed)


def from_files(session: Session, files: list[Any]) -> Session:
    """Recordings of the programs of ``session``, analysed like it."""
    protocols = engine.protocols_of(session)
    runs = []
    for file in files:
        recording = open_cl1_file(file, load_signal=False)
        group = recording.source_metadata.get("learning_lab_group")
        if group not in protocols:
            raise ValueError(
                f"{recording.name} does not say which group it belongs to. "
                "Use files that a program of the Neural Learning Lab made.")
        runs.append((align(recording, protocols[group]), recording))
    return engine.analyse(session.experiment, engine.settings_of(session),
                          runs, session.seed)


def phases_table(session: Session) -> None:
    """Rate, bursts and synchronization in every phase, on the result page."""
    with st.expander("Activity in every phase"):
        found = session.tables["phases"].groupby(
            ["group", "phase"], sort=False).mean(numeric_only=True)
        table(found.drop(columns="culture").round(3).reset_index(),
              f"lab_phases_{session.key}", "activity in every phase")
