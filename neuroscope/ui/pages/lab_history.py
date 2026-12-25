"""Neural Learning Lab: saved sessions and comparisons between them."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.recording import Recording
from neuroscope.learning import engine
from neuroscope.learning.files import open_session
from neuroscope.learning.sessions import differing_settings, overview
from neuroscope.ui import state
from neuroscope.ui.components import chart, header, section, table
from neuroscope.ui.learning import common
from neuroscope.visualization import learning as charts

MOST = 20       # sessions in one comparison


def render(recording: Recording | None) -> None:
    common.collect()
    header("Experiment History",
           "Every session with its settings and its result.", None)
    history = common.history()
    if history.folder is None:
        st.caption("In this public demo, sessions are kept only until you "
                   "close the page.")
    else:
        st.caption(f"Sessions are saved in {history.folder}. They hold "
                   "settings and results, not spikes.")
    if history.problems:
        st.warning("These files could not be read and were left out: "
                   + ", ".join(history.problems))
    with section():
        _open()
    sessions = history.all()
    if not sessions:
        st.info("There are no sessions yet. Run one of the experiments.")
        return
    with section("All sessions"):
        found = overview(sessions)
        found["experiment"] = found["experiment"].map(
            lambda k: engine.EXPERIMENTS[k].title
            if k in engine.EXPERIMENTS else k)
        found["created_utc"] = common.short_time(found["created_utc"])
        table(found.drop(columns="session").round(3), "lab_sessions",
              "learning lab sessions")
    with section("Compare sessions"):
        _compare()
    with section("Notes and tidying up"):
        _tidy()


def _open() -> None:
    with st.expander("Add a saved session"):
        file = st.file_uploader("Session (JSON or zip)", ["json", "zip"],
                                key="lab_session_file")
        if file and st.button("Add this session", key="lab_session_add"):
            common.keep(open_session(file.getvalue()))
            state.notify("The session was added.")
            st.rerun()


def _compare() -> None:
    history = common.history()
    kinds = [k for k in engine.EXPERIMENTS if history.of(k)]
    newest = kinds.index(history.all()[0].experiment)
    kind = st.selectbox("Experiment", kinds, newest, key="lab_compare_kind",
                        format_func=lambda k: engine.EXPERIMENTS[k].title)
    sessions = history.of(kind)
    names = {s.key: common.label(s) for s in sessions}
    chosen = st.multiselect(
        "Sessions", list(names), list(names)[:8], format_func=names.get,
        max_selections=MOST, key=f"lab_compare_{kind}")
    picked = [s for s in sessions if s.key in chosen]
    if not picked:
        raise ValueError("Choose at least one session.")
    rows = overview(picked)
    main = rows["main comparison"].iloc[0]
    if rows["main comparison"].nunique() > 1:
        st.warning("The sessions have different main comparisons, for example "
                   "with and without a control group. Only those like the "
                   "newest one are drawn.")
        rows = rows[rows["main comparison"] == main]
    chart(charts.session_forest(rows, main), "lab_forest")
    st.caption(
        "Oldest at the top. Sessions with the same seed use the same simulated "
        "cultures and are no independent repeats. If you run many sessions "
        "and show the best, the p-value of that one means nothing."
    )
    if len(picked) > 1:
        different = differing_settings(picked)
        different.columns = [common.label(s) for s in picked]
        if len(different):
            st.markdown("**Settings that differ**")
            st.dataframe(different, width="stretch")
        else:
            st.caption("All settings are the same.")
        values = {common.label(s): {k: str(v) for k, v in s.numbers.items()}
                  for s in picked}
        st.markdown("**Results**")
        st.dataframe(values, width="stretch")


def _tidy() -> None:
    history = common.history()
    sessions = history.all()
    names = {s.key: f"{engine.EXPERIMENTS[s.experiment].title}, "
                    f"{common.label(s)}" for s in sessions
             if s.experiment in engine.EXPERIMENTS}
    key = st.selectbox("Session", list(names), format_func=names.get,
                       key="lab_tidy")
    session = history.get(key)
    note = st.text_area("Note", session.note, key=f"lab_note_{key}",
                        max_chars=4_000)
    left, right = st.columns(2)
    if left.button("Save the note", key="lab_note_save"):
        common.keep(common.with_note(session, note))
        state.notify("The note was saved.")
        st.rerun()
    sure = right.checkbox("Yes, this session can go", key=f"lab_sure_{key}")
    if right.button("Delete the session", disabled=not sure,
                    key="lab_delete"):
        history.remove(key)
        state.notify("The session was deleted.")
        st.rerun()
