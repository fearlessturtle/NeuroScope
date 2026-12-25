"""Teach a simulated network to play a game."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neuroscope.case_studies import first_lesson as shipped
from neuroscope.core.quantum import chance_up
from neuroscope.core.recording import SYNTHETIC, Recording
from neuroscope.core.teaching import (
    GAMES,
    SCRAMBLED,
    SENSE,
    SILENT,
    TAUGHT,
    DoubleSlit,
    Food,
    Lesson,
    Played,
    QubitLock,
    Shapes,
    motor_groups,
    teach,
)
from neuroscope.integrations.cortical_labs.quantum_program import as_script
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    metrics,
    origin_banner,
    section,
    table,
)
from neuroscope.ui.learning import quantum
from neuroscope.ui.scenes import lesson_scene, use_scenes
from neuroscope.visualization import study

GAME_NOTES = {
    **quantum.NOTES,
    Food.name: "A walker on a small field smells where the food is. The "
               "network turns it or walks ahead, and is told after every step "
               "whether that was a good idea.",
    Shapes.name: "Eight dots show a cross, a ring or a bar, with mistakes in "
                 "them. The network has to say which one it is.",
}
STRENGTHS = {"Careful": 0.002, "Normal": 0.005, "Hasty": 0.03}
STEPS = (
    ("1. It sees", "Pulses on eight electrodes say what happens in the game."),
    ("2. It fires", "The pulses travel through connections, and other "
                    "electrodes start to fire."),
    ("3. It moves", "Each move has its own group of electrodes. The busiest "
                    "group wins."),
    ("4. It is told", "After a good move all electrodes get a calm, orderly "
                      "burst. After a bad one they get noise."),
)


def first_lesson() -> Played:
    return shipped.played()


@st.cache_data(show_spinner=False, max_entries=6)
def _teach(lesson: Lesson) -> str:
    return teach(lesson).to_json()


def render(recording: Recording | None) -> None:
    header(
        "Teach the Neurons",
        "Can a network learn a quantum experiment if all it gets are pulses?",
        None,
    )
    origin_banner(SYNTHETIC, "NeuroScope learning network")
    st.info(
        "No living cells are involved. The network is simulated, and how it "
        "learns was written into it. The page shows how such an experiment "
        "works and how to tell learning from luck. " + quantum.HONEST
    )
    for column, (title, text) in zip(st.columns(4), STEPS):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.markdown(text)
    played = st.session_state.get("lesson") or first_lesson()
    with section():
        lesson = _form(played.lesson)
        if lesson:
            with st.spinner("The networks are playing..."):
                played = Played.from_json(_teach(lesson))
            st.session_state.lesson = played
    with section():
        _game(played)
    with section():
        quantum.about(played.lesson.game, "teach")
    with section():
        _result(played)
    with section():
        _living()
    with section():
        _program(played.lesson)


def _form(now: Lesson) -> Lesson | None:
    with st.form("lesson_form"):
        left, right = st.columns(2)
        game = left.selectbox("Game", list(GAMES),
                              list(GAMES).index(now.game))
        minutes = right.slider("Length of the lesson (minutes)", 2, 40,
                               int(now.minutes))
        names = list(STRENGTHS)
        chosen = [n for n in names if STRENGTHS[n] == now.learning]
        strength = left.select_slider(
            "How fast it changes its mind", names,
            chosen[0] if chosen else "Normal",
            help="A hasty network learns quickly, but one lucky or unlucky "
                 "move can undo what it knew.",
        )
        cultures = right.slider(
            "Networks in each group", 4, 40, now.cultures,
            help="Every network is different. More of them make the result "
                 "more certain.",
        )
        start = st.form_submit_button("Start the lesson", type="primary")
    return Lesson(
        game, float(minutes), cultures, STRENGTHS[strength], now.seed
    ) if start else None


def game_scene(game: type, connections: dict[str, np.ndarray],
               frames: dict[str, list]) -> dict[str, object]:
    """What the scene needs to replay a game."""
    answers = game in (DoubleSlit, Shapes)
    return {
        "game": game.name, "moves": list(game.moves), "sense": list(SENSE),
        "groups": [list(g) for g in motor_groups(len(game.moves))],
        "connections": {k: np.asarray(v).tolist()
                        for k, v in connections.items()},
        "frames": frames,
        "step_s": 1.5 if game in (DoubleSlit, QubitLock) else game.step_s,
        "size": getattr(game, "size", 0),
        "walls": getattr(game, "walls", []),
        "up_chance": chance_up(
            np.arange(8) * QubitLock.turn_deg).round(4).tolist(),
        "good_name": "right" if answers else "good",
        "bad_name": "wrong" if answers else "bad",
    }


def _game(played: Played) -> None:
    lesson = played.lesson
    st.subheader(f"Watch it play: {lesson.game}")
    st.markdown(GAME_NOTES[lesson.game])
    if not use_scenes():
        st.caption("The game needs the 3D scenes, which are off in this look.")
        return
    game = GAMES[lesson.game]
    lesson_scene(game_scene(game, played.connections, played.replays))
    st.caption(
        "One of the taught networks. Bright electrodes are active, and the "
        "arcs are the connections that change. Switch between before and "
        "after to see the difference. Drag to turn."
    )


def _result(played: Played) -> None:
    game = GAMES[played.lesson.game]
    found = played.summary()
    st.subheader("Did it learn, or was it luck?")
    st.markdown(verdict(played))
    metrics({
        "Taught, at the start": f"{found.loc[TAUGHT, 'first']:.0f}%",
        "Taught, at the end": f"{found.loc[TAUGHT, 'last']:.0f}%",
        "Random feedback, at the end": f"{found.loc[SCRAMBLED, 'last']:.0f}%",
        "No feedback, at the end": f"{found.loc[SILENT, 'last']:.0f}%",
    })
    chart(study.learning_curve(played.scores, game.score_name), "lesson_curve")
    st.caption(
        "Lines are means, and the bands hold the middle half of the networks. "
        "The three groups start with the same networks. One gets honest "
        "feedback, one gets just as much but at random, and one gets none."
    )
    st.subheader("What changed inside")
    left, right = st.columns(2)
    with left:
        chart(study.connection_map(
            played.connections["before"], game.moves, "Before the lesson"
        ), "lesson_before")
    with right:
        chart(study.connection_map(
            played.connections["after"], game.moves, "After the lesson"
        ), "lesson_after")
    st.markdown({
        DoubleSlit.name: "Each sense is one zone of the screen, from one side "
                         "to the other. After a good lesson the zones where "
                         "stripes are bright (1, 4, 5 and 8) drive "
                         "*stripes*, and the dark ones between them drive "
                         "*no stripes*. Nobody told the network that.",
        QubitLock.name: "Sense 1 means that the qubit points up, and the "
                        "others go round clockwise. After a good lesson "
                        "sense 1 drives *measure*, the next ones *turn "
                        "left* and the last ones *turn right*, always the "
                        "short way to up. Sense 5 points down, where both "
                        "ways are equally short.",
        Food.name: "Sense 1 means that the food is straight ahead, and the "
                   "others go round clockwise. After a good lesson sense 1 "
                   "drives *forward*, the next ones *right* and the last "
                   "ones *left*.",
        Shapes.name: "Each sense is one dot of the picture. After a good "
                     "lesson each shape is driven by its own dots.",
    }[game.name])
    with st.expander("All scores"):
        table(played.scores, "lesson_scores", "scores")
    method_note("lesson")


def verdict(played: Played) -> str:
    """What the comparison with both controls says, in one or two sentences."""
    found = played.summary()
    last = played.scores[
        played.scores["block"] == played.scores["block"].max()
    ].pivot(index="culture", columns="condition", values="score")
    best = last[[SCRAMBLED, SILENT]].max(axis=1)
    ahead, many = int((last[TAUGHT] > best).sum()), len(last)
    text = (
        f"At the end, **{ahead} of {many}** taught networks did better than "
        "both of their twins without useful feedback. "
    )
    gap = found.loc[TAUGHT, "last"] - found.loc[[SCRAMBLED, SILENT], "last"].max()
    if ahead >= 0.8 * many and gap >= 10:
        return text + "Practice alone changed little, so the feedback did it."
    if ahead > 0.6 * many and gap > 3:
        return text + (
            "That is a small lead. A longer lesson or more networks would "
            "make it clearer."
        )
    return text + "That could be luck. This lesson shows no learning."


def _living() -> None:
    with st.expander("What happened with living cells?"):
        st.markdown(
            "**Pong, 2022.** Researchers led by Cortical Labs let mouse and "
            "human nerve cells in a dish play a simple Pong, with orderly "
            "pulses after a hit and noise after a miss. They reported longer "
            "rallies within minutes, and none in the controls. They also "
            "wrote that the cells seemed to start again in each session. "
            "[Kagan et al. 2022]"
            "(https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182)\n\n"
            "**Finding food, 2026.** Cortical Labs published the program and "
            "the scores of a game in which cells follow a smell. It tests "
            "which way of telling the cells about the game works best. "
            "[embodied-neurocomputation on GitHub]"
            "(https://github.com/Cortical-Labs/embodied-neurocomputation)\n\n"
            "How to read that second one: we averaged its published table of "
            "scores (group 4, all settings together). Living cells got 1.33 "
            "points per game, and random data from the simulator got 1.53. So "
            "across all settings there was no advantage. The authors look at "
            "the best settings instead, which is a different question.\n\n"
            "The games on this page use the same kind of feedback, in our own "
            "code. As far as we know, nobody has given living cells the "
            "quantum tasks."
        )


def _program(lesson: Lesson) -> None:
    with st.expander("The double slit on the official Cortical Labs API"):
        st.markdown(
            "This program gives the double-slit task to a culture through the "
            "public CL API: it sends the electrons as pulses, reads the "
            "spikes, and gives the feedback. It runs in the simulator of "
            "[cl-sdk](https://github.com/Cortical-Labs/cl-sdk), whose spikes "
            "are random and ignore pulses. So it does **not** learn there, "
            "and is right only by luck. It stops if it finds a real device."
        )
        code = as_script(lesson.minutes)
        st.download_button("Download double_slit.py", code,
                           "double_slit.py", "text/x-python")
        st.code(code, "python")
