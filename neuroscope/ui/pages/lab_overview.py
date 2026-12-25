"""Neural Learning Lab: what runs, what came out last, and the way on."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.recording import Recording
from neuroscope.learning import engine
from neuroscope.learning.behavior.tasks import FULL
from neuroscope.learning.experiments.base import TREATED
from neuroscope.learning.sessions import Session, overview
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    metrics,
    number,
    origin_banner,
    section,
    table,
)
from neuroscope.ui.learning import closedloop, common
from neuroscope.visualization import learning as charts


def render(recording: Recording | None) -> None:
    common.collect()
    header(
        "Learning Overview",
        "Do nerve cells in a dish change with experience, and how would one "
        "know?", None,
    )
    st.markdown(
        "The Neural Learning Lab has six experiments, and four games of which "
        "two are about quantum physics. Each one stimulates a culture, "
        "measures what changes, and compares it with a control. The cultures "
        "are simulated here. The same analysis opens recordings of a real one."
    )
    sessions = common.history().all()
    last = sessions[0] if sessions else None
    with section():
        _now(last)
    common.running("")
    with section("The six experiments"):
        _experiments()
    if last is None:
        st.info("Nothing has been run yet. Open an experiment and press Run "
                "the experiment. It takes a few seconds.")
        return
    with section(f"Last session: {engine.EXPERIMENTS[last.experiment].title}"):
        _last(last)
    with section("Recent sessions"):
        rows = overview(sessions[:10])
        rows["experiment"] = rows["experiment"].map(
            lambda k: engine.EXPERIMENTS[k].title)
        rows["created_utc"] = common.short_time(rows["created_utc"])
        table(rows[["created_utc", "experiment", "origin", "cultures",
                    "result", "difference", "low", "high"]].round(3),
              "lab_recent", "recent sessions")
        common.link("Experiment History", "All sessions and comparisons")


def _active(session: Session) -> str:
    """Electrodes with spikes, in the last part of the experiment."""
    if "phases" not in session.tables:
        return "Not measured"
    phases = session.tables["phases"]
    part = phases[(phases["phase"] == phases["phase"].iloc[-1])
                  & (phases["group"] == TREATED)]
    return f"{part['active_electrodes'].mean():.0f} of {len(engine.USABLE)}"


def _now(last: Session | None) -> None:
    job, live = common.job(), state.live_monitor()
    metrics({
        "Current experiment": job.title if job else (
            f"None. Last: {engine.EXPERIMENTS[last.experiment].title}"
            if last else "None"),
        "Recording": (
            f"Simulating, {job.share:.0%}" if job else
            f"Live source {live.status}"
            if live.status in ("running", "paused", "reconnecting")
            else "Not recording"),
        "Active channels": _active(last) if last else "Not available",
        "Saved sessions": number(len(common.history().all())),
    })


def _experiments() -> None:
    history = common.history()
    keys = list(engine.EXPERIMENTS)
    for first in range(0, len(keys), 3):
        for column, key in zip(st.columns(3), keys[first:first + 3]):
            experiment = engine.EXPERIMENTS[key]
            done = history.of(key)
            with column.container(border=True, height="stretch"):
                st.markdown(f"**{keys.index(key) + 1}. "
                            f"{common.PAGE_OF[key]}**")
                st.markdown(experiment.question)
                st.caption(
                    f"{common.SIGNS.get(done[0].verdict, '')} Last result: "
                    f"{done[0].verdict}" if done else "Not run yet")
                common.link(common.PAGE_OF[key], "Open")
    common.link("Neural Behavior Lab", "The games: Neural Behavior Lab")


def _last(session: Session) -> None:
    origin_banner(session.origin, session.source)
    st.markdown(f"**{session.verdict.capitalize()}.** {session.statement}")
    metrics({k: str(v) for k, v in session.numbers.items()},
            min(4, max(1, len(session.numbers))))
    st.caption(session.caution)
    protocols = engine.protocols_of(session)
    if protocols:
        st.markdown("**Stimulus history of one culture**")
        chart(charts.protocol_chart(protocols[TREATED]), "lab_last_protocol")
        trials = session.tables["trials"]
        part = trials[trials["group"] == TREATED]
        if len(part):
            chart(charts.response_course(
                part, protocols[TREATED], "evoked",
                "Response trend, mean over cultures", "spikes"),
                "lab_last_trend")
    else:
        st.markdown("**Response trend**")
        closedloop.curve(session)
        history = session.tables["history"]
        st.markdown("**Feedback history of one network**")
        chart(charts.success_share(history, (FULL,)), "lab_last_feedback")
    same = common.history().of(session.experiment)
    if len(same) > 1:
        rows = overview(same[:8])
        rows = rows[rows["main comparison"] == rows["main comparison"].iloc[0]]
        chart(charts.session_forest(
            rows, f"Sessions compared: {rows['main comparison'].iloc[0]}"),
            "lab_last_forest")
