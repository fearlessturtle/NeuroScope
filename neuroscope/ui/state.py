"""What the session holds: recordings, settings and computed results."""

from __future__ import annotations

import os
from collections.abc import Callable, Hashable
from dataclasses import astuple
from typing import Any, TypeVar

import streamlit as st

from neuroscope.core.pipeline import AnalysisSettings
from neuroscope.core.recording import Recording
from neuroscope.integrations.live_monitor import LiveMonitor

T = TypeVar("T")
MAX_RESULTS = 80

# The demo shares a small server between its visitors.
DEMO_MAX_RECORDINGS = 2
DEMO_MAX_RESULTS = 20
DEMO_ARRAY_S = 10
DEMO_RATE_HZ = 12_500    # half the rate of a CL1, for half the memory


def is_demo() -> bool:
    """
    True in the public online demo.

    The demo leaves out everything that reaches this computer or the network:
    devices, files by path, and downloads. Set NEUROSCOPE_DEMO=1 to try it.
    """
    return os.environ.get("NEUROSCOPE_DEMO", "").strip().lower() in (
        "1", "true", "yes", "on"
    )


def init() -> None:
    """Create the session. Applies a requested switch of recording."""
    s = st.session_state
    s.setdefault("library", {})
    s.setdefault("results", {})
    s.setdefault("next_key", 1)
    s.setdefault("settings", AnalysisSettings())
    s.setdefault("open_ephys", {"host": "localhost", "port": 5556})
    s.setdefault("messages", [])
    # A widget's value can only be set before the widget is drawn.
    if "switch_to" in s:
        s.active = s.pop("switch_to")
    if s.get("active") not in s.library:
        s.active = next(iter(s.library), None)


LOOKS = ("lab", "living", "modern", "classic")


def look() -> str:
    """The chosen look, one of ``LOOKS``."""
    chosen = st.session_state.get(
        "look", os.environ.get("NEUROSCOPE_LOOK", "").strip().lower()
    )
    return chosen if chosen in LOOKS else LOOKS[0]


def has_world() -> bool:
    """Whether the app opens in the 3D world."""
    return look() in ("lab", "living")


def classic_look() -> bool:
    return look() == "classic"


def motion() -> bool:
    """Whether scenes may move by themselves."""
    return st.session_state.get("motion", True)


def pals() -> bool:
    """Whether Nova and Pixel are on the pages."""
    return st.session_state.get("pals", True)


def array_rate_hz() -> int:
    """Sampling rate of generated arrays."""
    return DEMO_RATE_HZ if is_demo() else 25_000


def library() -> dict[int, Recording]:
    return st.session_state.library


def active() -> Recording | None:
    return library().get(st.session_state.get("active"))


def add(recording: Recording, message: str | None = None) -> None:
    """Keep a recording and make it the active one after the next rerun."""
    names = {r.name for r in library().values()}
    base, number = recording.name, 2
    while recording.name in names:
        recording.name = f"{base} ({number})"
        number += 1
    if is_demo():
        while len(library()) >= DEMO_MAX_RECORDINGS:
            remove(next(iter(library())))
    key = st.session_state.next_key
    st.session_state.next_key += 1
    library()[key] = recording
    st.session_state.switch_to = key
    notify(message or f"{recording.name} is ready.")


def remove(key: int) -> None:
    library().pop(key, None)
    results = st.session_state.results
    for name in [n for n in results if n[0] == key]:
        del results[name]


def notify(text: str) -> None:
    """Show a message after the next rerun."""
    st.session_state.messages.append(text)


def settings() -> AnalysisSettings:
    return st.session_state.settings


def _hashable(value: Any) -> Hashable:
    if isinstance(value, AnalysisSettings):
        return _hashable(astuple(value))
    if isinstance(value, dict):
        return tuple((k, _hashable(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    return value


def cached(
    name: str, compute: Callable[[], T], *parameters: Any,
    key: int | None = None,
) -> T:
    """
    Compute once per recording and set of parameters.

    Every parameter that changes the result must be passed. The key of the
    recording stands for its data, which never changes after loading.
    """
    results = st.session_state.results
    place = (
        st.session_state.active if key is None else key,
        name, _hashable(parameters),
    )
    if place not in results:
        with st.spinner("Calculating..."):
            value = compute()
        limit = DEMO_MAX_RESULTS if is_demo() else MAX_RESULTS
        while len(results) >= limit:
            del results[next(iter(results))]
        results[place] = value
    return results[place]


@st.cache_resource
def live_monitor() -> LiveMonitor:
    """One monitor for the app, because a device has one connection."""
    return LiveMonitor()
