"""Neural Learning Lab: pattern recognition."""

from __future__ import annotations

from neuroscope.core.recording import Recording
from neuroscope.ui.learning import openloop, views


def render(recording: Recording | None) -> None:
    openloop.page(
        "pattern",
        "Different patterns of pulses go to the culture in mixed order. A "
        "classifier then tries to name each pattern from the spikes that "
        "followed. Is it right more often after many repetitions?",
        views.pattern,
    )
