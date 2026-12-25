"""One experiment at a time, in the background, so that pages stay usable."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Generic, TypeVar

log = logging.getLogger("neuroscope.learning")
T = TypeVar("T")


class Stopped(Exception):
    """The user stopped the job."""


class Job(Generic[T]):
    """
    ``work`` gets a function that takes its progress from 0 to 1.

    The thread never touches Streamlit. Pages read ``share``, ``result`` and
    ``error``.
    """

    def __init__(self, title: str, key: str,
                 work: Callable[[Callable[[float], None]], T]) -> None:
        self.title, self.key = title, key
        self.share = 0.0
        self.result: T | None = None
        self.error = ""
        self._work = work
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"learning-{key}", daemon=True)
        self._thread.start()

    def _progress(self, share: float) -> None:
        if self._stop.is_set():
            raise Stopped
        self.share = min(1.0, max(0.0, share))

    def _run(self) -> None:
        try:
            self.result = self._work(self._progress)
        except Stopped:
            self.error = "The experiment was stopped. Nothing was saved."
        except ValueError as error:
            self.error = str(error)
        except Exception as error:
            log.exception("%s failed", self.title)
            self.error = f"{type(error).__name__}: {error}"

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> None:
        self._stop.set()

    def wait(self, timeout_s: float | None = None) -> None:
        self._thread.join(timeout_s)
