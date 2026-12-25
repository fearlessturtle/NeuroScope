"""Neural Learning Lab: reward-based learning in a closed loop."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.recording import Recording
from neuroscope.integrations.cortical_labs.quantum_program import as_script
from neuroscope.learning import engine
from neuroscope.learning.sessions import Session
from neuroscope.ui.components import header, method_note, section
from neuroscope.ui.learning import closedloop, common

RESULT, FEEDBACK, TRIALS, INSIDE, NUMBERS, DEVICE, SAVE = (
    "Result", "Kinds of feedback", "Every trial", "Connections", "Numbers",
    "Cortical Labs", "Save",
)


def render(recording: Recording | None) -> None:
    experiment = engine.EXPERIMENTS[closedloop.KEY]
    common.collect()
    header(experiment.title, experiment.question, None)
    st.markdown(
        "The activity of the network moves something, and the outcome comes "
        "back as pulses: orderly and predictable after a success, noise after "
        "a failure. Four other groups show whether it was the feedback that "
        "helped."
    )
    common.about(
        experiment, " Calling the feedback a reward is a figure of speech: "
        "whether it reinforces anything has to be measured.")
    with section("Set it up"):
        closedloop.setup("reward")
    common.running(closedloop.KEY)
    with section("What came out"):
        session = common.choose_session(closedloop.KEY)
        if session is None:
            st.caption("Start the task to see a result.")
            return
        common.show_verdict(session)
        view = st.radio(
            "View", [RESULT, FEEDBACK, TRIALS, INSIDE, NUMBERS, DEVICE, SAVE],
            horizontal=True, label_visibility="collapsed",
            key="lab_reward_view")
        with section():
            {RESULT: closedloop.curve, FEEDBACK: closedloop.feedback,
             TRIALS: closedloop.trials, INSIDE: closedloop.connections,
             NUMBERS: _numbers, DEVICE: _device,
             SAVE: common.show_save}[view](session)
    common.link("Neural Behavior Lab", "Watch the network play")
    method_note("lesson")


def _numbers(session: Session) -> None:
    common.show_tests(session)
    common.show_tables(session)
    common.show_definitions(("Performance improvement",
                             "Change beyond the control",
                             "Classification accuracy", "Mean firing rate"))


def _device(session: Session) -> None:
    st.markdown(
        "**Simulator mode** is what you see on this page. A closed loop "
        "cannot be written down as a list of pulses, so for the CL API there "
        "is a program that runs the double-slit task by itself. It runs in the simulator of "
        "cl-sdk, whose random spikes ignore pulses, so **nothing is learned "
        "there**. It stops when it finds a physical CL1, and it has never run "
        "on one. **NeuroScope itself never stimulates a device.**"
    )
    st.download_button(
        "Download double_slit.py", as_script(session.settings["minutes"]),
        "double_slit.py", "text/x-python", on_click="ignore",
        key="lab_program")
