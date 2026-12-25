"""Neural Learning Lab: the scientific documentation."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from neuroscope.core.recording import Recording
from neuroscope.ui.components import header

FOLDER = Path(__file__).resolve().parents[3] / "docs" / "neural_learning_lab"
DOCUMENTS = {
    "README.md": "About the lab",
    "neural_learning_fundamentals.md": "How neurons learn",
    "six_experiments_explained.md": "The six experiments explained",
    "neural_plasticity_and_memory.md": "Plasticity and memory",
    "closed_loop_learning.md": "Closed-loop learning",
    "quantum_games.md": "Quantum physics for beginners",
    "dishbrain_and_biological_computing.md":
        "DishBrain and biological computing",
    "experiment_protocols.md": "Protocols of the experiments",
    "simulator_vs_real_neurons.md": "Simulator and real neurons",
    "scientific_references.md": "References",
}
LINK = re.compile(r"\[([^\]]+)\]\((?!https?://)[^)]+\)")


def render(recording: Recording | None) -> None:
    header("Scientific Documentation",
           "The science behind the Neural Learning Lab, from zero.", None)
    if not FOLDER.is_dir():
        st.info("The documents are in docs/neural_learning_lab of the "
                "NeuroScope repository. This installation came without them.")
        return
    name = st.selectbox("Document", list(DOCUMENTS),
                        format_func=DOCUMENTS.get, key="lab_document")
    text = (FOLDER / name).read_text(encoding="utf-8")
    find = st.text_input("Find a part", key="lab_find",
                         placeholder="for example: habituation").strip()
    first, *parts = re.split(r"(?m)^(?=## )", text)
    if find:
        parts = [p for p in parts if find.lower() in p.lower()]
        if not parts:
            st.info("Nothing in this document has these words.")
        for part in parts:
            _show(part)
    else:
        _show(first)
        for part in parts:
            _show(part)
    st.download_button("Download this document", text, name, "text/markdown",
                       on_click="ignore", key="lab_document_save")


def _show(text: str) -> None:
    """Links to other files do not work inside the app, so they become bold."""
    def bold(match: re.Match[str]) -> str:
        return f"**{match[1]}**"

    st.markdown(LINK.sub(bold, text).replace("$", r"\$").replace("~", r"\~"))
