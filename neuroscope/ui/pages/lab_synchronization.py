"""Neural Learning Lab: neural synchronization."""

from __future__ import annotations

from neuroscope.core.recording import Recording
from neuroscope.ui.learning import openloop, views


def render(recording: Recording | None) -> None:
    openloop.page(
        "synchronization",
        "The same silence is recorded before and after stimulation at four "
        "sites. Do more electrodes fire together afterwards?",
        views.synchronize,
    )
