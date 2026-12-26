"""The 3D world and its explanations: real results, and nothing missing."""

import json
from base64 import b64decode
from xml.etree import ElementTree

import numpy as np
import pytest

from neuroscope.case_studies import eyes, first_lesson
from neuroscope.core.pipeline import AnalysisSettings, run_analysis
from neuroscope.integrations.synthetic import synthetic_mea
from neuroscope.ui import drawings, explain, look
from neuroscope.ui.shell import PAGES, WORLD
from neuroscope.visualization import world_data

TITLES = {title for group in PAGES.values() for title in group}


@pytest.fixture(scope="module")
def result(mea):
    return run_analysis(mea, AnalysisSettings())


def sent(app):
    """What the browser gets."""
    return json.loads(
        app.get("component_instance")[0].proto.json_args
    )["data"]


def test_the_columns_are_the_rates_of_the_dashboard(result):
    part = world_data.array_part(result)
    rates = result.tables["firing_rates"].set_index("channel")
    for node in part["nodes"]:
        row = rates.loc[int(node["id"])]
        assert node["v"] == pytest.approx(row["mean_rate_hz"])
        assert node["spikes"] == row["spike_count"]
    assert len(part["replay"]["spikes"]) == len(result.recording.spikes)


def test_leaving_out_the_signal_does_not_change_a_result(mea, result):
    fast = run_analysis(world_data.spikes_only(mea), AnalysisSettings())
    assert np.allclose(
        fast.tables["connectivity"], result.tables["connectivity"]
    )
    assert np.allclose(
        fast.tables["firing_rates"]["mean_rate_hz"],
        result.tables["firing_rates"]["mean_rate_hz"],
    )
    assert mea.has_signals


def test_the_example_without_a_signal_has_the_same_spikes():
    options = {"duration_s": 3.0, "channels": 16, "stimulus_interval_s": 0.7}
    full = synthetic_mea(**options).spikes
    fast = synthetic_mea(**options, include_signals=False).spikes
    assert full[["timestamp_s", "channel"]].equals(
        fast[["timestamp_s", "channel"]]
    )


def test_the_traces_keep_their_peaks(mea):
    part = world_data.traces_part(mea, 1.0)
    rows = int(mea.sampling_rate_hz)
    shown = mea.signals[:rows, :8].astype(float)
    shown = np.abs(shown - np.median(shown, axis=0))
    assert part["peak"] == pytest.approx(shown.max(), rel=0.01)
    assert np.abs(part["values"]).max() == 1
    assert len(part["channels"]) == len(part["values"]) == 8


def test_scalp_recordings_get_no_cells(eeg):
    part = world_data.array_part(run_analysis(eeg, AnalysisSettings()))
    assert part["cells"] is False and part["replay"] is None
    assert "RMS" in part["label"] and part["maximum"] > 0


def test_the_study_in_the_world_is_the_published_one():
    found = eyes.published()
    places = {n: eyes.head_position(n) for n in found["electrode_db"]}
    part = world_data.study_part(found, places, eyes.ELECTRODES)
    assert part["closed"] == found["spectrum_closed_db"]
    assert {n["id"]: n["v"] for n in part["nodes"]} == found["electrode_db"]


def test_the_world_opens_with_a_labelled_example(open_page):
    app = open_page(WORLD)
    assert not app.exception
    data = sent(app)
    assert data["exhibition"] == explain.EXHIBITION
    assert data["origin"]["label"] == "SYNTHETIC"
    assert len(data["array"]["nodes"]) == 64 and data["array"]["cells"]
    assert data["network"]["links"]
    assert data["look"] == "lab"
    taught = first_lesson.played().replays["after"]
    assert data["lesson"]["after"][5] == {
        "watched": taught[5]["game"][0], "landed": taught[5]["game"][1:],
        "move": taught[5]["move"], "outcome": taught[5]["outcome"],
    }


def test_the_world_shows_the_open_recording(open_page, mea):
    data = sent(open_page(WORLD, mea))
    assert data["origin"]["name"] == mea.name
    assert len(data["array"]["nodes"]) == mea.channel_count


def test_the_world_has_a_way_round_without_webgl(open_page):
    app = open_page("Dashboard")
    app.session_state["no_webgl"] = True
    app = app.run()
    assert not app.exception and not app.get("component_instance")


def test_every_page_is_explained_and_can_be_reached():
    places = {p.title for p in (explain.ARRAY, *explain.PLACES)}
    assert places <= TITLES
    # not in the world
    assert TITLES - places == {
        WORLD, "Dashboard", "Guide", "Settings", *PAGES["Neural Learning Lab"]
    }
    assert {s.page for s in explain.BASICS if s.page} <= TITLES
    assert {c.page for c in explain.CHARTS} <= TITLES
    assert {s.drawing for s in explain.BASICS} == set(drawings.DRAWINGS)
    for name in drawings.DRAWINGS:
        svg = b64decode(drawings.picture(name).split(",")[1])
        assert ElementTree.fromstring(svg).tag.endswith("svg")


def test_words_can_be_searched(open_page):
    app = open_page("What Everything Means")
    app.text_input(key="find_word").set_value("thermostat").run()
    assert any("No word" in i.value for i in app.info)
    app.text_input(key="find_word").set_value("raster").run()
    assert not app.exception
    assert any("**Raster.**" in m.value for m in app.markdown)


def test_recoloring_leaves_data_and_signed_scales_alone():
    signed = [[0.0, "#338CED"], [0.5, "#2B3240"], [1.0, "#EB6263"]]
    figure = {
        "data": [
            {"y": [1, 2], "line": {"color": "#338CED"}},
            {"z": [[1]], "colorscale": signed},
            {"name": "Negative", "line": {"color": "#338CED"}},
        ],
    }
    new = look._recolor(figure, look.GREENS)["data"]
    assert new[0] == {"y": [1, 2], "line": {"color": "#0FA986"}}
    assert new[1]["colorscale"] == signed
    assert new[2] == figure["data"][2]


def test_older_looks_have_no_world(open_page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    script = "from neuroscope.ui.shell import run\nrun()"
    app = AppTest.from_string(script, default_timeout=60).run()
    assert app.get("component_instance")
    assert WORLD in app.session_state["pages"]
    monkeypatch.setenv("NEUROSCOPE_LOOK", "modern")
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception
    assert WORLD not in app.session_state["pages"]
    assert app.title[0].value == "NeuroScope"
