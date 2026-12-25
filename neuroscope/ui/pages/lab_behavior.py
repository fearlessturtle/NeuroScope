"""Neural Learning Lab: tasks in a virtual environment."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.recording import SYNTHETIC, Recording
from neuroscope.core.teaching import DoubleSlit, QubitLock, Shapes
from neuroscope.learning import engine
from neuroscope.learning.behavior.maze import Maze
from neuroscope.ui.components import header, origin_banner, section
from neuroscope.ui.learning import closedloop, common, quantum

TASKS = {
    "Quantum: Double Slit": DoubleSlit.name,
    "Quantum: Unlock the Qubit": QubitLock.name,
    "Neural Navigation": Maze.name,
    "Pattern Discrimination": Shapes.name,
}


def render(recording: Recording | None) -> None:
    common.collect()
    header(
        "Neural Behavior Lab",
        "How would one see that a network gets better at a task?", None,
    )
    origin_banner(SYNTHETIC, engine.NETWORK)
    st.info(
        "These are simulated tasks for simulated networks. No living cells "
        "play here, and how the networks learn was written into them. The "
        "page shows how such an experiment is built and judged. "
        + quantum.HONEST
    )
    for column, (title, game) in zip(st.columns(len(TASKS)), TASKS.items()):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.markdown(closedloop.GAME_NOTES[game])
    title = st.radio("Task", list(TASKS), horizontal=True, key="lab_task")
    game = TASKS[title]
    with section():
        quantum.about(game, "lab")
    with section("Set it up"):
        closedloop.setup(f"game_{list(TASKS.values()).index(game)}", game)
    common.running(closedloop.KEY)
    with section("What came out"):
        among = [s for s in common.history().of(closedloop.KEY)
                 if s.settings["game"] == game]
        session = common.choose_session(closedloop.KEY, among)
        if session is None:
            st.caption(f"Start {title} to see a result.")
            return
        common.show_verdict(session)
    with section("Watch it"):
        closedloop.watch(session)
    with section("Over the sessions"):
        closedloop.curve(session)
        closedloop.performance(session)
    common.link("Reward-Based Learning",
                "Compare the kinds of feedback, and save the session")
