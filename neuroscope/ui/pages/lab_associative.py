"""Neural Learning Lab: associative learning."""

from __future__ import annotations

from neuroscope.core.recording import Recording
from neuroscope.ui.learning import openloop, views


def render(recording: Recording | None) -> None:
    openloop.page(
        "associative",
        "Stimulus B follows shortly after stimulus A, many times. Then A comes "
        "alone. Does the culture now answer partly as if B had come?",
        views.associate,
    )
