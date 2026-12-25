"""The physics behind the two quantum games, to try by hand."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neuroscope.core import quantum
from neuroscope.core.teaching import DoubleSlit, QubitLock
from neuroscope.ui.components import chart, metrics
from neuroscope.visualization import quantum as charts

HONEST = (
    "The network learns a task that is built on quantum physics. It does not "
    "understand physics, and nothing in it is quantum. Neither are the nerve "
    "cells: there is no evidence here, and no claim, that neurons work by "
    "quantum effects."
)
NOTES = {
    DoubleSlit.name:
        "Electrons fly through two slits, one at a time, and leave dots on a "
        "screen. If nobody watches which slit they take, the dots form "
        "stripes. If somebody does, the stripes are gone. The network gets 12 "
        "dots and has to say whether the path was watched.",
    QubitLock.name:
        "A lock opens only if a qubit answers \"up\". The network feels at "
        "which of eight angles the qubit points. It can turn it, or measure "
        "it and hope. The answer is a throw of dice, but the closer the qubit "
        "points to up, the better the odds.",
}


def about(game: str, key: str) -> None:
    """Explain a quantum game. Other games have nothing here."""
    if game == DoubleSlit.name:
        _double_slit(key)
    elif game == QubitLock.name:
        _qubit(key)


def _double_slit(key: str) -> None:
    with st.expander("The physics: the double-slit experiment (çift yarık "
                     "deneyi), to try yourself", expanded=True):
        st.markdown(
            "Send single electrons at a wall with two narrow slits. Each one "
            "lands as **one dot**, like a tiny ball. But after many of them, "
            "the dots form **stripes**, which only waves can make. Each "
            "electron behaves like a wave that goes through both slits, and "
            "is found in one place when it arrives.\n\n"
            "Now record which slit each electron took. The **stripes "
            "disappear**. It does not take a person who looks: it is enough "
            "that the path leaves a trace anywhere. Know the path a little, "
            "and the stripes fade a little."
        )
        left, right = st.columns(2)
        known = left.slider(
            "How well is the path watched? (%)", 0, 100, 0, 5,
            key=f"{key}_watched")
        many = right.select_slider(
            "Electrons", [12, 50, 200, 1000, 5000, 20000], 1000,
            key=f"{key}_electrons",
            help="The network gets only 12 at a time.")
        landed = quantum.land(np.random.default_rng(many), (many,),
                              known / 100)
        chart(charts.dots(landed), f"{key}_dots")
        chart(charts.screen(landed, known / 100), f"{key}_screen")
        st.caption(
            f"Computed for slits {quantum.SLIT_NM:.0f} nm wide and "
            f"{quantum.APART_NM:.0f} nm apart and electrons of "
            f"{quantum.ELECTRON_EV:.0f} eV, whose wavelength is "
            f"{1000 * quantum.wavelength_nm():.0f} trillionths of a metre. "
            "Bach et al. did this with real electrons in 2013. The stripes "
            f"have {100 * np.sqrt(1 - (known / 100) ** 2):.0f}% of their full "
            "contrast, the most that is allowed when the path is known this "
            "well (Englert 1996)."
        )
        st.markdown(
            "**How well can anyone do?** With only "
            f"{DoubleSlit.electrons} dots, stripes can appear or hide by "
            "chance. Even a perfect player is right in only "
            f"**{quantum.best_score(DoubleSlit.electrons):.0f}%** of the "
            "cases, and guessing gives 50%."
        )
        _sources()


def _qubit(key: str) -> None:
    with st.expander("The physics: one qubit, to try yourself",
                     expanded=True):
        st.markdown(
            "A bit is 0 or 1. A **qubit** can point in any direction between "
            "\"up\" and \"down\". But when you **measure** it, it answers "
            "only up or down, and from then on it is what it answered. The "
            "direction sets the odds: at 0 degrees it always answers up, at 90 "
            "degrees half of the time, at 180 degrees never.\n\n"
            "**Turning** a qubit is no gamble. Real quantum computers do both "
            "with short pulses: turn first, measure last. That is also the "
            "best way to open the lock."
        )
        left, right = st.columns(2)
        angle = left.slider("Angle of the qubit (degrees from up)", 0, 360,
                            45, 15, key=f"{key}_angle")
        many = right.select_slider(
            "Qubits to measure, all prepared alike",
            [1, 10, 100, 1000, 10000], 100, key=f"{key}_asked")
        up = quantum.measure(np.random.default_rng([many, angle]),
                             np.full(many, float(angle)))
        metrics({
            "Chance of up": f"{100 * float(quantum.chance_up(angle)):.0f}%",
            "Answered up": f"{int(up.sum()):,} of {many:,}",
        }, 2)
        chart(charts.qubit_chance(angle, float(up.mean()), many),
              f"{key}_chance")
        st.caption(
            "One measurement never tells the angle, only up or down. The "
            "network is told the angle because the qubit was prepared that "
            "way, not because anyone measured it. In the game, the angle "
            "takes steps of 45 degrees and stays in one plane."
        )
        _sources()


def _sources() -> None:
    st.markdown(
        "**Read more.** "
        "[Bach et al. 2013, double slit with single electrons]"
        "(https://iopscience.iop.org/article/10.1088/1367-2630/15/3/033018), "
        "[Tonomura et al. 1989, stripes grow dot by dot]"
        "(https://doi.org/10.1119/1.16104), "
        "[Englert 1996, path and stripes]"
        "(https://doi.org/10.1103/PhysRevLett.77.2154), "
        "[Dür and Heusler 2013, physics of a single qubit]"
        "(https://arxiv.org/abs/1312.1463)"
    )
