"""Sessions, forms, progress and results of the lab."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import fields, replace
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import streamlit as st

from neuroscope.core.recording import SYNTHETIC
from neuroscope.exports.files import safe_name, to_json
from neuroscope.learning import engine
from neuroscope.learning import metrics as learned
from neuroscope.learning.culture import CultureSettings
from neuroscope.learning.experiments.base import (
    CHANGED,
    DESCRIPTIVE,
    SAME,
    UNCLEAR,
    per_culture,
)
from neuroscope.learning.files import session_zip, settings_json
from neuroscope.learning.sessions import History, Session, default_folder
from neuroscope.ui import state
from neuroscope.ui.components import metrics, number, origin_banner, table
from neuroscope.ui.learning.jobs import Job

T = TypeVar("T")
DEMO_CULTURES = 10
DEMO_SESSIONS = 12
KEPT = 12

PAGE_OF = {
    "pattern": "Pattern Recognition", "associative": "Associative Learning",
    "habituation": "Habituation", "reward": "Reward-Based Learning",
    "synchronization": "Neural Synchronization",
    "retention": "Memory & Retention",
}
SIGNS = {CHANGED: "▲", SAME: "■", UNCLEAR: "?", DESCRIPTIVE: "·"}
MEANING = {
    CHANGED: "The treated cultures changed more than the control.",
    SAME: "No difference to the control was shown. That does not prove that "
          "there is none.",
    UNCLEAR: "The test and the interval disagree. More cultures would tell.",
    DESCRIPTIVE: "There is no control group, so nothing can be concluded.",
}
MECHANISMS = {
    "pairing": "Links stimuli that follow each other",
    "tiring": "Tires when a path is used often",
    "coupling": "Joins in network bursts more after stimulation",
}


def history() -> History:
    """Saved sessions. The public demo keeps them in memory only."""
    if "lab_history" not in st.session_state:
        st.session_state.lab_history = History(
            None if state.is_demo() else default_folder())
    return st.session_state.lab_history


def keep(session: Session) -> None:
    found = history()
    try:
        found.add(session)
    except ValueError as error:
        state.notify(str(error))
    if state.is_demo():
        for old in found.all()[DEMO_SESSIONS:]:
            found.remove(old.key)
    st.session_state[f"lab_show_{session.experiment}"] = session.key


def job() -> Job | None:
    return st.session_state.get("lab_job")


def collect() -> None:
    """Take the result of a job that has ended. Called by every lab page."""
    now = job()
    if now is None or now.running:
        return
    st.session_state.lab_job = None
    if now.error:
        st.session_state.lab_message = (now.key, now.error)
    elif now.result is not None:
        keep(now.result)
        state.notify(f"{now.title}: {now.result.verdict}.")


def start(title: str, key: str,
          work: Callable[[Callable[[float], None]], Session]) -> None:
    if job() is not None:
        raise ValueError("Another experiment is still running.")
    st.session_state.pop("lab_message", None)
    st.session_state.lab_job = Job(title, key, work)
    st.rerun()


@st.fragment(run_every=1.0)
def progress() -> None:
    """Shows the running experiment and updates itself."""
    now = job()
    if now is None:
        return
    if not now.running:
        st.rerun()
    st.progress(now.share, f"{now.title} is running, {now.share:.0%}. You can "
                           "look at other pages meanwhile.")
    if st.button("Stop", key="lab_stop"):
        now.stop()


def running(key: str) -> bool:
    """Show progress or the last problem. True while anything runs."""
    problem = st.session_state.get("lab_message")
    if problem and problem[0] == key:
        st.warning(problem[1])
    if job() is None:
        return False
    progress()
    return True


def remember(name: str, compute: Callable[[], T], *parts: Hashable) -> T:
    """Spikes and replays are not saved. They are made again when needed."""
    kept = st.session_state.setdefault("lab_made", {})
    place = (name, *parts)
    if place not in kept:
        with st.spinner("Calculating..."):
            value = compute()
        while len(kept) >= KEPT:
            del kept[next(iter(kept))]
        kept[place] = value
    return kept[place]


def settings_form(kind: type, key: str, columns: int = 3,
                  leave_out: tuple[str, ...] = ()) -> dict[str, Any]:
    """A field for every setting, with its limits and its help text."""
    chosen: dict[str, Any] = {}
    shown = [f for f in fields(kind) if f.name not in leave_out]
    for first in range(0, len(shown), columns):
        row = st.columns(columns)
        for column, f in zip(row, shown[first:first + columns]):
            about, place = f.metadata, f"lab_{key}_{f.name}"
            text = about["help"] or None
            if about["choices"]:
                options = list(about["choices"])
                chosen[f.name] = column.selectbox(
                    about["label"], options, options.index(f.default),
                    key=place, help=text)
                continue
            cast = type(f.default)
            low, high = cast(about["low"]), cast(about["high"])
            step = (max(1, int(f.default) // 10) if cast is int else
                    f.default / 10 if f.default else 0.1)
            chosen[f.name] = column.number_input(
                about["label"], low, high, f.default, step, key=place,
                help=text, format=None if cast is int else (
                    "%.3f" if step < 0.01 else "%.2f"))
    return chosen


def group_form(key: str) -> tuple[int, int]:
    """Cultures in each group, and the seed."""
    left, right = st.columns(2)
    most = DEMO_CULTURES if state.is_demo() else 40
    cultures = left.slider(
        "Cultures in each group", 2, most, 10, key=f"lab_{key}_cultures",
        help="The culture is the unit of every comparison. With fewer than 6 "
             "pairs, the permutation test cannot reach p < 0.05.")
    seed = right.number_input(
        "Seed", 0, 1_000_000, 1, key=f"lab_{key}_seed",
        help="The same settings and seed give exactly the same result.")
    return cultures, int(seed)


def culture_form(key: str) -> CultureSettings:
    """Which ways of changing are built into the simulated culture."""
    start_ = CultureSettings()
    with st.expander("The simulated culture"):
        st.markdown(
            "The culture is a model. Each way of changing is written into it "
            "and can be switched off. With all of them off nothing can be "
            "learned, so the experiment should report no change. That is the "
            "best check of an analysis."
        )
        names = st.multiselect(
            "What this culture can do", list(MECHANISMS), list(MECHANISMS),
            format_func=MECHANISMS.get, key=f"lab_{key}_mechanisms")
        a, b, c = st.columns(3)
        rate = a.number_input(
            "Spontaneous rate per electrode (Hz)", 0.1, 5.0, start_.rate_hz,
            0.1, key=f"lab_{key}_rate")
        answer = b.number_input(
            "Strength of the answers", 0.0, 3.0, start_.answer, 0.1,
            key=f"lab_{key}_answer",
            help="Expected spikes on an electrode at the stimulated place "
                 "after a strong pulse.")
        lasting = c.number_input(
            "Share of a change that lasts", 0.0, 1.0, start_.lasting, 0.1,
            key=f"lab_{key}_lasting",
            help="The rest fades with a time constant of "
                 f"{start_.forget_s / 60:.0f} minutes.")
    return CultureSettings(
        rate_hz=rate, answer=answer, lasting=lasting,
        **{n: 0.0 for n in MECHANISMS if n not in names},
    )


def choose_session(experiment: str, among: list[Session] | None = None,
                   ) -> Session | None:
    """The newest session, or the one that the user picks."""
    found = history().of(experiment) if among is None else among
    if not found:
        return None
    keys = [s.key for s in found]
    names = {s.key: label(s) for s in found}
    place = f"lab_show_{experiment}"
    # Kept apart from the widget, which forgets its value on other pages.
    if st.session_state.get(place) not in keys:
        st.session_state[place] = keys[0]
    picked = st.selectbox(
        "Session", keys, keys.index(st.session_state[place]),
        format_func=names.get, key=f"{place}_{st.session_state[place]}")
    if picked != st.session_state[place]:
        st.session_state[place] = picked
        st.rerun()
    return next(s for s in found if s.key == picked)


def label(session: Session) -> str:
    # With seconds, because two sessions with the same text cannot be told
    # apart in the list.
    time = f"{session.created_utc[:10]} {session.created_utc[11:19]} UTC"
    if session.origin != SYNTHETIC:
        time += f", {session.origin}"
    task = f", {session.settings['game']}" if "game" in session.settings else ""
    return (f"{SIGNS.get(session.verdict, '')} {time}{task}, "
            f"{session.cultures} cultures, seed {session.seed}, "
            f"{session.verdict}")


def show_verdict(session: Session) -> None:
    origin_banner(session.origin, session.source)
    st.markdown(f"#### {SIGNS.get(session.verdict, '')} "
                f"{session.verdict.capitalize()}")
    st.markdown(session.statement)
    metrics({k: v if isinstance(v, str) else number(v)
             for k, v in session.numbers.items()},
            min(4, max(1, len(session.numbers))))
    st.caption(f"{MEANING.get(session.verdict, '')} {session.caution}")


def show_tests(session: Session) -> None:
    st.markdown("**Comparisons, with one number for each culture**")
    table(session.tests.rename(columns={
        "low": "95% low", "high": "95% high", "p_value": "p",
        "p_corrected": "p, corrected",
    }), f"lab_tests_{session.key}", f"{session.experiment} tests")
    st.caption(
        "The first row is the main comparison. It was chosen beforehand, and "
        "the result above follows from it alone. The other rows are corrected "
        "for their number (Holm). p comes from a permutation test. The effect "
        "size is the difference divided by its standard deviation (Hedges)."
    )


def show_tables(session: Session, leave_out: tuple[str, ...] = ()) -> None:
    names = [n for n in session.tables if n not in leave_out]
    name = st.selectbox("Table", names, key=f"lab_table_{session.key}",
                        format_func=str.capitalize)
    table(session.tables[name], f"lab_{session.key}_{name}",
          f"{session.experiment} {name}")


def show_definitions(names: tuple[str, ...] = ()) -> None:
    with st.expander("How each measure is defined"):
        st.dataframe(pd.DataFrame([
            {"Measure": n, "Definition": d.text,
             "Made for this lab": "yes" if d.own else ""}
            for n, d in learned.DEFINITIONS.items()
            if not names or n in names
        ]), hide_index=True, width="stretch")


def show_signals(session: Session, group: str, number_: int) -> None:
    """RMS, SNR and quality need a voltage, which has to be drawn first."""
    st.markdown("**Voltage signal**")
    st.caption(
        "The simulated culture gives spike times only. For these measures, "
        "noise and spike shapes are drawn around the spikes of the last 5 "
        "seconds, on 8 electrodes. The values describe that drawing. They "
        "show how the measures work and say nothing about learning."
    )
    if not st.checkbox("Draw a voltage and measure it",
                       key=f"lab_voltage_{session.key}"):
        return
    protocol, recording = example(session, group, number_)

    def measure() -> tuple[pd.DataFrame, pd.DataFrame]:
        drawn = learned.with_voltage(recording, protocol.duration_s - 5)
        return learned.signal_metrics(drawn, state.settings().mains_hz)

    signals, bands = remember("signals", measure, session.key, group, number_)
    table(signals, f"lab_signals_{session.key}", "signal measures")
    table(bands, f"lab_bands_{session.key}", "band power")


def example(session: Session, group: str, number_: int) -> tuple[Any, Any]:
    return remember("example", lambda: engine.example(session, group, number_),
                    session.key, group, number_)


def pick_culture(session: Session, key: str) -> tuple[str, int]:
    left, right = st.columns(2)
    group = left.radio("Group", list(engine.protocols_of(session)),
                       horizontal=True, format_func=str.capitalize,
                       key=f"lab_{key}_group")
    number_ = right.number_input(
        "Culture", 1, session.cultures, 1, key=f"lab_{key}_culture") - 1
    return group, int(number_)


def show_save(session: Session) -> None:
    name = safe_name(session.key)
    st.markdown(
        "The zip holds the settings, protocols, all tables and tests, the "
        "programs for the CL API, and the spikes of one culture of each group."
    )
    a, b, c = st.columns(3)
    if a.button("Prepare the zip", key=f"lab_zip_{session.key}"):
        st.session_state.lab_zip = (session.key, session_zip(session))
    ready = st.session_state.get("lab_zip")
    if ready and ready[0] == session.key:
        a.download_button("Download the zip", ready[1], f"{name}.zip",
                          "application/zip", on_click="ignore",
                          key=f"lab_zip_save_{session.key}")
    b.download_button("Download the session (JSON)", session.to_json,
                      f"{name}.json", "application/json", on_click="ignore",
                      key=f"lab_json_{session.key}")
    c.download_button("Download the settings (JSON)",
                      lambda: to_json(settings_json(session)),
                      f"{name}_settings.json", "application/json",
                      on_click="ignore", key=f"lab_settings_{session.key}")
    if engine.can_repeat(session) and st.button(
            "Run it again with the same seed", key=f"lab_again_{session.key}",
            disabled=job() is not None,
            help="The result must be exactly the same."):
        start(engine.EXPERIMENTS[session.experiment].title,
              session.experiment, lambda p: engine.repeat(session, p))


def link(title: str, text: str = "") -> None:
    """A link to another page. Tests draw pages without navigation."""
    pages = st.session_state.get("pages")
    if pages:
        st.page_link(pages[title], label=text or title)


def about(experiment: Any, extra: str = "") -> None:
    for column, (name, text) in zip(st.columns(3), (
        ("What should happen", experiment.hypothesis),
        ("What it is compared with", experiment.control),
        ("What decides", experiment.main_measure + "."),
    )):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{name}**")
            st.markdown(text)
    st.info(
        "The cultures here are simulated, and their ways of changing are "
        "written into the model. A change shows that the experiment and its "
        "analysis work. It is no evidence that living neurons learn." + extra
    )
    link("Scientific Documentation",
         "The science behind this experiment, step by step")


def mean_by_electrode(channels: tuple[int, ...], values: np.ndarray
                      ) -> dict[int, float]:
    return {int(c): float(v) for c, v in zip(channels, values)}


def per_culture_mean(data: pd.DataFrame, value: str, group: str,
                     **chosen: Any) -> float:
    return float(per_culture(data, value, group, **chosen).mean())


def with_note(session: Session, note: str) -> Session:
    return replace(session, note=note.strip())


def short_time(times: pd.Series) -> pd.Series:
    """2026-01-31 18:05, still in UTC."""
    return times.str.slice(0, 16).str.replace("T", " ")
