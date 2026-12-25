"""Neural Learning Lab: memory and retention."""

from __future__ import annotations

from neuroscope.core.recording import Recording
from neuroscope.ui.learning import openloop, views


def render(recording: Recording | None) -> None:
    openloop.page(
        "retention",
        "Training is followed by a test at once and by another one after a "
        "long rest. How much of the change is still there?",
        views.retain,
    )
