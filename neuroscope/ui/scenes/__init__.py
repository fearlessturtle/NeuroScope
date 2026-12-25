"""
The three.js scenes, as a Streamlit component without a build step.

``web/scene.js``, ``web/world.js`` and ``web/lesson.js`` are the
readable sources.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from neuroscope.ui import state
from neuroscope.ui.components import chart

_component = components.declare_component(
    "neuroscope_scene", path=str(Path(__file__).with_name("web"))
)


def scene(
    data: dict[str, Any], key: str, height: int = 640,
    classic: Callable[[], go.Figure] | None = None,
) -> None:
    """Show a scene from ``visualization.scene_data``.

    ``classic`` makes the Plotly view with the same values.
    """
    if not use_scenes():
        if classic is not None:
            chart(classic(), key)
        return
    answer = _component(
        data={**data, "motion": state.motion(), "look": state.look()}, height=height,
        key=f"scene_{key}", default=None,
    )
    if answer == "no-webgl":
        st.session_state.no_webgl = True
        st.rerun()


def world(data: dict[str, Any]) -> dict[str, Any] | str | None:
    """Show the 3D world. Returns where the user wants to go, if anywhere."""
    return _component(
        data={**data, "mode": "world", "motion": state.motion(),
              "look": state.look()}, height=600,
        key="world_scene", default=None,
    )


def lesson_scene(data: dict[str, Any], height: int = 560) -> None:
    """Show a network that plays a game, from ``core.teaching``."""
    answer = _component(
        data={**data, "mode": "lesson", "motion": state.motion(),
              "look": state.look()}, height=height,
        key="lesson_scene", default=None,
    )
    if answer == "no-webgl":
        st.session_state.no_webgl = True
        st.rerun()


def use_scenes() -> bool:
    return not state.classic_look() and not st.session_state.get("no_webgl")
