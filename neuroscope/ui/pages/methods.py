"""All method notes in one place."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.methods import as_markdown
from neuroscope.core.recording import Recording
from neuroscope.ui.components import header


def render(recording: Recording | None) -> None:
    header("Methods and Limits", "What every analysis does, assumes and "
           "cannot show.", None)
    text = as_markdown().split("\n", 2)[2]
    st.markdown(text.replace("$", r"\$").replace("~", r"\~"))
