"""Closed-loop tasks: the feedback experiment and the games."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from neuroscope.core.quantum import best_score
from neuroscope.core.teaching import DoubleSlit, Food, QubitLock, Shapes
from neuroscope.learning import engine
from neuroscope.learning.behavior.maze import Maze
from neuroscope.learning.behavior.tasks import (
    CONDITIONS,
    FULL,
    GAMES,
    RANDOM,
    RewardSettings,
)
from neuroscope.learning.sessions import Session
from neuroscope.ui.components import chart, metrics, table
from neuroscope.ui.learning import common, quantum
from neuroscope.ui.pages.teach import game_scene
from neuroscope.ui.scenes import lesson_scene, use_scenes
from neuroscope.visualization import learning as charts
from neuroscope.visualization import study

KEY = "reward"
GAME_NOTES = {
    **quantum.NOTES,
    Maze.name: "A walker looks for targets between obstacles. Electrodes say "
               "in which direction the shortest way goes and whether the "
               "target is near. Three groups turn it or let it walk.",
    Shapes.name: "Eight dots show a cross, a ring or a bar, with mistakes in "
                 "them. The busiest of three groups is the answer.",
    Food.name: "As navigation, on an open field without obstacles.",
}


def setup(place: str, game: str | None = None) -> None:
    """The form. ``game`` fixes the task."""
    chosen = common.settings_form(
        RewardSettings, place, leave_out=("game",) if game else ())
    if game:
        chosen["game"] = game
    settings = RewardSettings(**chosen)
    if not game:
        st.caption(GAME_NOTES[settings.game])
    cultures, seed = common.group_form(place)
    engine.prepare(KEY, settings)
    if st.button("Start the task", type="primary", key=f"lab_{place}_run",
                 disabled=common.job() is not None):
        common.start(f"{settings.game} with five kinds of feedback", KEY,
                     lambda p: engine.run(KEY, settings, cultures, seed,
                                          progress=p))


def curve(session: Session) -> None:
    kind = GAMES[session.settings["game"]]
    best = best_score(DoubleSlit.electrons) if kind is DoubleSlit else None
    chart(charts.scores(session.tables["scores"], kind.score_name, best=best),
          "lab_scores")
    st.caption(
        "Means over the networks. Bands are 95% intervals. All groups start "
        "with the same networks and the same game. After each break, part of "
        "what changed is lost, by the share in the settings."
    )


def feedback(session: Session) -> None:
    """What the kinds of feedback did, and what followed a signal."""
    st.dataframe(
        [{"Feedback": n.capitalize(), "What the network gets": text}
         for n, text in CONDITIONS.items()],
        hide_index=True, width="stretch")
    found = session.tables["scores"]
    found = found.assign(place=found["session"] * 100 + found["part"])
    rows = []
    for name in CONDITIONS:
        part = found[found["group"] == name]
        ends = [part[part["place"] == p].groupby("culture").mean(
            numeric_only=True) for p in (part["place"].min(),
                                         part["place"].max())]
        rows.append({
            "Feedback": name.capitalize(),
            "Score at the start (%)": ends[0]["score"].mean(),
            "Score at the end (%)": ends[1]["score"].mean(),
            "Improvement (points)": (
                ends[1]["score"] - ends[0]["score"]).mean(),
            "Rate at the start (Hz)": ends[0]["rate_hz"].mean(),
            "Rate at the end (Hz)": ends[1]["rate_hz"].mean(),
            "Lead of the winning group (spikes)": ends[1]["margin"].mean(),
        })
    table(pd.DataFrame(rows).round(2), f"lab_feedback_{session.key}",
          "feedback protocols")
    st.markdown("**Does the network repeat what was followed by a good "
                "signal?**")
    part = session.tables["repeats"]
    part = part[part["group"] == RANDOM]
    metrics({
        "Same move again, after a good signal":
            f"{part['after_good'].mean():.1f}%",
        "Same move again, after a bad signal":
            f"{part['after_bad'].mean():.1f}%",
        "Difference (points)": float(part["difference"].mean()),
    }, 3)
    st.caption(
        "From the group with random feedback, the next time that it feels the "
        "same. Only there does the signal not depend on the move, so a "
        "difference would come from the signal itself. With honest feedback, "
        "good signals follow moves that the network prefers anyway."
    )


def trials(session: Session) -> None:
    history = session.tables["history"]
    chart(charts.success_share(history, (FULL, RANDOM)), "lab_success")
    st.markdown("**Every trial of one network**")
    names = {1: "good", -1: "bad", 0: "none"}
    shown = history.drop(columns="culture").copy()
    for column in ("outcome", "feedback"):
        shown[column] = shown[column].map(names)
    table(shown[["group", "session", "trial", "time_s", "outcome",
                 "feedback"]], f"lab_history_{session.key}", "trials")


def _replay(session: Session) -> dict[str, object]:
    return common.remember("replay", lambda: engine.replay(session),
                           session.key)


def watch(session: Session) -> None:
    if not engine.can_repeat(session):
        raise ValueError("There is no replay for this session.")
    game = GAMES[session.settings["game"]]
    found = _replay(session)
    frames = found["frames"]
    if not {"before", "after"} <= set(frames):
        raise ValueError("The task is too short for a replay.")
    if use_scenes():
        lesson_scene(game_scene(game, found["connections"], frames))
        st.caption("One network with contingent feedback, in the first and "
                   "the last moments of the task. The cells are simulated.")
    if game is Maze:
        for column, (when, title) in zip(st.columns(2), (
                ("before", "Way at the start"), ("after", "Way at the end"))):
            with column:
                chart(charts.field_trail(frames[when], title),
                      f"lab_trail_{when}")
        st.caption(
            f"The first and the last {len(frames['before']) * game.step_s:.0f}"
            " seconds of the same network.")


def connections(session: Session) -> None:
    game = GAMES[session.settings["game"]]
    found = _replay(session)["connections"]
    for column, (when, title) in zip(st.columns(2), (
            ("before", "At the start"), ("after", "At the end"))):
        with column:
            chart(study.connection_map(np.asarray(found[when]), game.moves,
                                       title), f"lab_connections_{when}")
    st.caption("How strongly each sensory electrode drives each move. In a "
               "living culture this cannot be read off. The model knows it "
               "because it is a model.")


def performance(session: Session) -> None:
    """What only one of the tasks has."""
    game = session.settings["game"]
    if game == Maze.name:
        found = session.tables["task"].groupby("group", sort=False)[
            ["targets", "bumps", "path_efficiency"]].mean()
        table(found.reset_index().rename(columns={
            "group": "feedback", "targets": "targets reached",
            "bumps": "walked into obstacles",
            "path_efficiency": "shortest way, % of the way walked",
        }).round(1), f"lab_navigation_{session.key}", "navigation")
        st.caption("Means over the networks, for all sessions together.")
    elif game == QubitLock.name:
        found = session.tables["task"].groupby("group", sort=False)[
            ["measured", "opened", "opened_percent"]].mean()
        table(found.reset_index().rename(columns={
            "group": "feedback", "measured": "qubits measured",
            "opened": "locks opened",
            "opened_percent": "opened, % of the measured",
        }).round(1), f"lab_qubit_{session.key}", "locks")
        st.caption(
            "Means over the networks, for all sessions together. Measuring "
            "without turning opens half of the locks. Turning first opens "
            "nearly all, because a qubit that points up always answers up.")
    elif game == Shapes.name and "answers" in session.tables:
        found = session.tables["answers"]
        for column, when, title in zip(
                st.columns(2), ("start", "end"),
                ("At the start of each session", "At the end of each session")):
            part = found[found["when"] == when].rename(
                columns={"session": "number"})
            grid = part.groupby(["group", "number"], sort=False)[
                "accuracy"].mean().unstack().round(1)
            grid.columns = [f"session {c}" for c in grid.columns]
            with column:
                st.markdown(f"**{title}**")
                st.dataframe(grid.reset_index(), hide_index=True,
                             width="stretch")
        st.caption(
            "Percent of the shapes that a classifier names from the activity "
            "of the answer electrodes. Guessing gives 33%. The score above "
            "counts the network's own answers instead. The classifier can be "
            "right where the network is wrong, because it may use the "
            "activity in any way."
        )
    else:
        found = session.tables["scores"].groupby(["group", "session"],
                                                 sort=False)
        grid = found["score"].mean().unstack().round(1)
        grid.columns = [f"session {c}, %" for c in grid.columns]
        table(grid.reset_index(), f"lab_success_{session.key}",
              "success in each session")
