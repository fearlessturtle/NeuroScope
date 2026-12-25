"""The three.js scenes and the look: same results as the Plotly views."""

import json
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from neuroscope import __version__
from neuroscope.case_studies import eyes
from neuroscope.core.experiment import (
    CLOSED,
    ExperimentPlan,
    channel_change,
    pulse_times,
)
from neuroscope.integrations.cortical_labs import experiment as runs
from neuroscope.visualization import scene_data
from neuroscope.visualization.neural_3d import (
    animated_scene,
    electrode_scene,
    network_scene,
)

WEB = Path(scene_data.__file__).parents[1] / "ui" / "scenes" / "web"


@pytest.fixture
def graph(mea):
    found = nx.Graph()
    found.add_nodes_from(mea.channel_ids)
    for n, (a, b) in enumerate([(0, 1), (1, 2), (3, 9), (4, 15)]):
        value = 0.4 + 0.1 * n if n != 2 else -0.7
        found.add_edge(a, b, weight=abs(value), correlation=value)
    return found


def points(figure):
    return next(t for t in figure.data if "text" in (t.mode or ""))


def line_ends(figure):
    """Pairs of points joined in the Plotly links, with their sign."""
    ends = set()
    for trace in figure.data:
        if trace.name in ("Positive", "Negative"):
            xyz = np.array([trace.x, trace.y, trace.z], dtype=float).T
            for row in range(0, len(xyz), 3):
                ends.add((
                    tuple(xyz[row].round(6)), tuple(xyz[row + 1].round(6)),
                    trace.name == "Positive",
                ))
    return ends


def test_the_array_matches_the_plotly_view(mea, graph):
    values = {c: 0.5 * c for c in mea.channel_ids}
    figure = electrode_scene(mea, values, "Rate (Hz)", graph, 3)
    scene = scene_data.array_scene(mea, values, "Rate (Hz)", graph, 3)
    nodes, drawn = scene["nodes"], points(figure)
    assert [n["id"] for n in nodes] == list(drawn.text)
    assert np.allclose([n["x"] for n in nodes], drawn.x)
    assert np.allclose([n["y"] for n in nodes], drawn.y)
    assert np.allclose([n["v"] for n in nodes], drawn.z)
    assert scene["maximum"] == drawn.marker.cmax
    assert nodes[scene["selected"]]["id"] == "3"
    ends = {
        tuple(tuple(np.round([nodes[i]["x"], nodes[i]["y"], nodes[i]["v"]], 6))
              for i in (a, b)) + (sign > 0,)
        for a, b, _, sign in scene["links"]
    }
    assert len(ends) == 4 and ends == line_ends(figure)


def test_missing_values_are_drawn_as_zero(mea):
    scene = scene_data.array_scene(mea, {0: np.nan, 1: 2.0}, "Rate (Hz)")
    assert [n["v"] for n in scene["nodes"][:3]] == [0.0, 2.0, 0.0]
    json.dumps(scene, allow_nan=False)


def test_the_network_matches_the_plotly_view(graph):
    values = {n: float(graph.degree(n)) for n in graph}
    drawn = points(network_scene(graph, values, "Links"))
    scene = scene_data.network_scene_data(graph, values, "Links")
    for axis in "xyz":
        assert np.allclose([n[axis] for n in scene["nodes"]], drawn[axis])
    assert [n["v"] for n in scene["nodes"]] == list(drawn.customdata)
    assert {link[3] for link in scene["links"]} == {1, -1}
    with pytest.raises(ValueError, match="no channels"):
        scene_data.network_scene_data(nx.Graph(), {}, "Links")


def test_the_activity_matches_the_plotly_frames(mea):
    rng = np.random.default_rng(0)
    activity = pd.DataFrame(
        rng.random((300, len(mea.channel_ids))),
        index=np.arange(300) / 10, columns=mea.channel_ids,
    )
    frames = animated_scene(mea, activity, "Rate (Hz)").frames
    found = scene_data.activity_scene(mea, activity, "Rate (Hz)")["frames"]
    assert len(found["values"]) == len(found["times"]) == len(frames) == 100
    marks = next(t for t in frames[7].data if t.customdata is not None)
    assert np.allclose(found["values"][7], marks.customdata, atol=1e-5)


def test_the_replay_holds_the_recorded_spikes(mea):
    channels = list(mea.channel_ids)
    found = scene_data.spike_replay(mea, channels)
    spikes = mea.spikes.sort_values("timestamp_s", kind="stable")
    assert len(found["spikes"]) == len(spikes)
    assert np.allclose(
        [t for t, _ in found["spikes"]], spikes["timestamp_s"], atol=1e-4
    )
    assert [channels[n] for _, n in found["spikes"]] == list(spikes["channel"])


def test_a_long_replay_stops_early_and_says_when(mea, monkeypatch):
    monkeypatch.setattr(scene_data, "MAX_REPLAY_SPIKES", 20)
    found = scene_data.spike_replay(mea, list(mea.channel_ids))
    assert len(found["spikes"]) == 20
    assert found["end"] == pytest.approx(found["spikes"][-1][0], abs=1e-3)


def test_a_signal_without_spikes_has_no_replay(eeg):
    assert scene_data.array_scene(eeg, {}, "RMS", replay=True)["replay"] is None


def test_the_opening_scene_is_the_published_result():
    values = eyes.published()["electrode_db"]
    scene = scene_data.head_scene(
        values, {n: eyes.head_position(n) for n in values}, 30,
        eyes.ELECTRODES,
    )
    assert {n["id"]: n["v"] for n in scene["nodes"]} == values
    assert {n["id"] for n in scene["nodes"] if "mark" in n} \
        == set(eyes.ELECTRODES)


def test_the_experiment_replay_shows_its_own_pulses():
    plan = ExperimentPlan(baseline_s=5.0, stimulation_s=5.0, recovery_s=5.0)
    closed = runs.run_model(plan)[CLOSED]
    pulses = pulse_times(closed)
    change = channel_change(plan, closed)
    scene = scene_data.experiment_scene(plan, closed, change, pulses)
    replay = scene["replay"]
    assert (replay["start"], replay["end"]) == plan.phases()["stimulation"]
    assert np.allclose(replay["pulses"], pulses, atol=1e-4)
    marks = {n["id"]: n["mark"] for n in scene["nodes"] if "mark" in n}
    assert marks == {
        **{str(c): "trigger" for c in plan.trigger_channels},
        **{str(c): "stimulated" for c in plan.stimulate_channels},
    }


def test_the_scenes_need_no_internet():
    ours = [WEB / n for n in (
        "index.html", "scene.css", "scene.js", "world.css", "world.js",
        "lesson.js", "pals.js", "mascot.js", "mascot.css",
    )]
    for file in ours:
        assert not re.search(r"https?:|[\"'(]//\w", file.read_text("utf-8"))
    bundle = (WEB / "vendor" / "three.bundle.js").read_text("utf-8")
    assert "SPDX-License-Identifier: MIT" in bundle
    page = ours[0].read_text("utf-8")
    for name in re.findall(r'(?:src|href)="([^"]+)"', page):
        path, version = name.split("?v=")
        assert (WEB / path).is_file()
        assert version == __version__    # or browsers show old files
    for name in re.findall(r"url\(([^)]+)\)", ours[1].read_text("utf-8")):
        assert (WEB / name).is_file()


def scenes(app):
    return len(app.get("component_instance"))


def styles(app):
    return " ".join(str(h.proto.body) for h in app.get("html"))


def test_both_looks_show_the_same_numbers(open_page, mea):
    new = open_page("Dashboard", mea)
    assert not new.exception and scenes(new) == 1
    numbers = [(m.label, m.value) for m in new.metric]
    new.session_state["look"] = "classic"
    new.run()
    assert not new.exception and scenes(new) == 0
    assert [(m.label, m.value) for m in new.metric] == numbers
    assert "Oxanium" not in styles(new)


def test_the_look_can_be_changed_in_settings(open_page):
    app = open_page("Settings")
    assert "Oxanium" in styles(app)
    app.radio(key="look_choice").set_value("Classic, as in 5.1").run()
    assert not app.exception and "Oxanium" not in styles(app)
    app.radio(key="look_choice").set_value("Blue, as in 5.2").run()
    assert "Oxanium" in styles(app) and "#338CED" in styles(app)
    app.radio(key="look_choice").set_value("Green, as in 6.0").run()
    assert "#0FA986" in styles(app)


def test_the_classic_look_can_be_the_default(open_page, monkeypatch):
    monkeypatch.setenv("NEUROSCOPE_LOOK", "classic")
    app = open_page("Dashboard")
    assert scenes(app) == 0 and "Oxanium" not in styles(app)


def test_browsers_without_webgl_get_the_plotly_view(open_page, mea):
    app = open_page("3D Neural Visualization", mea)
    assert scenes(app) > 0
    plots = len(app.get("plotly_chart"))
    before = scenes(app)
    app.session_state["no_webgl"] = True
    app.run()
    assert not app.exception and scenes(app) == 0
    assert len(app.get("plotly_chart")) == plots + before
