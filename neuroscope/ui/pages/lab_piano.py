"""Neural Learning Lab: two networks learn a sonata."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.recording import SYNTHETIC, Recording
from neuroscope.learning.piano import culture, network, performance, score
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    metrics,
    origin_banner,
    section,
    table,
)
from neuroscope.visualization import piano as charts

PIANO = "https://fearlessturtle.github.io/player-piano/"


@st.cache_resource(show_spinner=False, max_entries=6)
def _practise(plan: culture.Practice) -> culture.Played:
    return culture.practise(plan)


@st.cache_resource(show_spinner=False, max_entries=6)
def _train(passes: int, hidden: int) -> network.Composer:
    return network.train(passes, hidden)


def render(recording: Recording | None) -> None:
    header(
        "Neurons at the Piano",
        "Can a network learn a sonata, and does sleep help it?", None,
    )
    origin_banner(SYNTHETIC, "NeuroScope piano networks")
    st.info(
        "No living cells play here. The first network imitates a culture on "
        "an electrode array, and both how it learns and what sleep does were "
        "written into it. The second is an ordinary artificial network. "
        f"[The Conscious Machine]({PIANO}) puts them at a piano in the dark."
    )
    with section("1. The simulated neurons practise"):
        _culture()
    with section("2. A neural network from scratch"):
        _network()
    with section("3. Let a recording choose the keys"):
        _recording(recording)
    method_note("pianists", "composer")


def _culture() -> None:
    st.markdown(
        "The music is the first four bars of Beethoven's sonata op. 27 no. 2, "
        "the right hand only. Pulses say which harmony it is and which note "
        "of the triplet. Nine groups of electrodes are nine keys. After a "
        "right key the network gets orderly feedback, after a wrong one "
        "noise. When it does not play, it sleeps."
    )
    left, middle, right = st.columns(3)
    lessons = left.slider("Lessons", 2, 8, 4, key="piano_lessons")
    rounds = middle.slider("Times through the music in a lesson", 10, 60, 30,
                           10, key="piano_rounds")
    sleep = right.slider("Sleep between two lessons (s)", 0, 300, 60, 20,
                         key="piano_sleep")
    with st.spinner("They are practising..."):
        played = _practise(culture.Practice(lessons, rounds, float(sleep)))
    st.markdown(verdict(played))
    metrics({
        "Right notes, start":
            f"{played.level(culture.ASLEEP, False).mean():.0f}%",
        "Right notes, end": f"{played.level(culture.ASLEEP).mean():.0f}%",
        "Twins kept awake, end":
            f"{played.level(culture.AWAKE).mean():.0f}%",
        "Random feedback, end":
            f"{played.level(culture.RANDOM).mean():.0f}%",
    })
    chart(charts.lessons(played.scores), "piano_lessons_chart")
    st.caption(
        f"Means of {played.practice.cultures} networks in each group. All "
        "four groups start as twins."
    )
    for column, (when, title) in zip(st.columns(2), (
            ("before", "before the lessons"), ("after", "after the lessons"))):
        with column:
            chart(charts.take(played.takes[when],
                              f"Played {title}"),
                  f"piano_{when}")
            st.audio(performance.sound([
                (f["time_s"], score.STEP_S, culture.KEYS[f["key"]], "hand")
                for f in played.takes[when]
            ]), sample_rate=performance.RATE)
    if played.sleep:
        chart(charts.slow_waves(played.sleep), "piano_waves")
        st.caption(
            "All electrodes are silent, then active together. In each active "
            "phase the network runs through four steps of the music, six "
            "times as fast as it plays."
        )
    with st.expander("All scores"):
        table(played.scores, "piano_scores", "piano scores")


def verdict(played: culture.Played) -> str:
    """What the comparisons say, in two or three sentences."""
    end = {c: played.level(c) for c in culture.CONDITIONS}
    useless = end[culture.RANDOM].combine(end[culture.NONE], max)
    ahead = int((end[culture.ASLEEP] > useless).sum())
    many = played.practice.cultures
    text = (f"At the end, **{ahead} of {many}** networks with honest feedback "
            "played better than both of their twins without it. ")
    slept, awake = (played.kept(c) for c in (culture.ASLEEP, culture.AWAKE))
    if not played.sleep:
        return text + "Nobody slept."
    return text + (
        f"Over a break, the score changed by {slept:+.0f} points with sleep "
        f"and by {awake:+.0f} points without. **That sleep protects what was "
        "learned is a rule of this model, not a discovery.**"
    )


def _network() -> None:
    st.markdown(
        "No library for machine learning is involved: the recurrent layer, "
        "backpropagation through time and the optimizer are about 100 lines "
        "of NumPy in `learning/piano/network.py`. It reads twelve bars of the "
        "sonata, with both hands, and learns to predict the next step. Then "
        "it goes on without the score."
    )
    left, middle, right = st.columns(3)
    passes = left.select_slider("Training passes", [10, 50, 100, 200, 400, 800],
                                400, key="piano_passes")
    freedom = middle.slider("Freedom", 0.5, 2.5, 1.5, 0.1, key="piano_freedom",
                            help="Low: it repeats the sonata. High: it takes "
                                 "risks.")
    seed = right.number_input("Piece number", 1, 9999, 1, key="piano_piece")
    with st.spinner("It reads the sonata..."):
        composer = _train(passes, network.HIDDEN)
    right_ = composer.accuracy()
    music = composer.compose(16, freedom, int(seed))
    metrics({
        "Next triplet note": f"{right_['hand']:.0f}%",
        "Next bass chord": f"{right_['bass']:.0f}%",
        "Next note of the tune": f"{right_['tune']:.0f}%",
        "Bars that are new": f"{composer.new_bars(music):.0f}%",
    })
    chart(charts.errors(composer.errors), "piano_errors")
    notes = composer.notes(music)
    chart(charts.roll(notes, "What it composed"), "piano_composed")
    st.audio(performance.sound(notes), sample_rate=performance.RATE)
    st.caption(
        "The first three numbers show how well it knows the piece by heart. "
        "They say nothing about pieces it has not seen."
    )


def _recording(recording: Recording | None) -> None:
    st.markdown(
        "The sonata gives the harmony, and the electrodes of the open "
        "recording choose which of its three notes sounds. No spikes, no "
        "note. This works with a `.h5` file from a **Cortical Labs CL1**, and "
        "with every other recording that has spikes. The recording was not "
        "made at a piano, so this is a way to listen to it, not music by the "
        "cells."
    )
    if recording is None:
        st.info("Open a recording under Data Acquisition, or load a synthetic "
                "array on the Dashboard.")
        return
    origin_banner(recording.origin, recording.source, recording.name)
    heard = performance.play_recording(recording)
    chart(charts.roll(heard.notes, "What the recording played", heard.asleep),
          "piano_recording")
    st.audio(performance.sound(heard.notes), sample_rate=performance.RATE)
    if heard.asleep:
        total = sum(b - a for a, b in heard.asleep)
        st.caption(f"Shaded: {total:.0f} s in which no electrode fired for at "
                   f"least {performance.QUIET_S:.0f} s.")
