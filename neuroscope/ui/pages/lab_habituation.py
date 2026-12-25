"""Neural Learning Lab: habituation."""

from __future__ import annotations

from neuroscope.core.recording import Recording
from neuroscope.ui.learning import openloop, views


def render(recording: Recording | None) -> None:
    openloop.page(
        "habituation",
        "One stimulus is repeated quickly, and the response to it may shrink. "
        "A second stimulus, and a rest at the end, show whether that is "
        "habituation or a tired culture.",
        views.habituate,
    )
