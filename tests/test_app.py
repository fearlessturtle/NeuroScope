"""The real app, page by page, without a browser."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from make_synthetic_recording import SAMPLE_FILE, sample_spikes

from neuroscope.core.recording import RECORDED, Recording
from neuroscope.integrations.synthetic import synthetic_eeg, synthetic_mea
from neuroscope.ui.shell import PAGES

ROOT = Path(__file__).resolve().parents[1]
TITLES = [title for group in PAGES.values() for title in group]


def check(app):
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def shown(app):
    return {m.label: m.value for m in app.metric}


def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    check(app)
    return app


def banners(app):
    return " ".join(str(h.proto.body) for h in app.get("html"))


@pytest.fixture(scope="module")
def recordings():
    spikes_only = synthetic_mea(10, 64, include_signals=False)
    one_spike = Recording(
        name="One spike", source="test",
        spikes=spikes_only.spikes.head(1),
    )
    broken = synthetic_eeg(20)
    broken.signals[50:60, 0] = np.nan
    flat = synthetic_eeg(20)
    flat.signals[:] = 0
    short = synthetic_mea(0.05, 8, burst_interval_s=None)
    return {
        "array": synthetic_mea(4, 16, stimulus_interval_s=0.7),
        "eeg": synthetic_eeg(30, lag_ms=20), "spikes only": spikes_only,
        "one spike": one_spike, "missing samples": broken, "flat": flat,
        "50 ms": short,
    }


@pytest.mark.parametrize("title", TITLES)
def test_pages_without_data(open_page, title):
    check(open_page(title))


@pytest.mark.parametrize("kind", [
    "array", "eeg", "spikes only", "one spike", "missing samples", "flat",
    "50 ms",
])
@pytest.mark.parametrize("title", TITLES)
def test_pages_with_data(open_page, recordings, title, kind):
    recording = recordings[kind]
    others = [recordings["array"]] if title == "Comparison" else []
    check(open_page(title, recording, *others))


@pytest.mark.parametrize("title", [
    "Dashboard", "Signal Analysis", "Frequency Analysis", "Spike Analysis",
    "Neural Network Analysis", "3D Neural Visualization", "Data Export",
])
def test_origin_is_on_every_page(open_page, recordings, title):
    text = banners(open_page(title, recordings["eeg"]))
    assert "SYNTHETIC" in text and "Not biological" in text
    assert "RECORDED" not in text


def test_recorded_and_hostile_names_are_safe(open_page, recordings):
    recording = recordings["eeg"].select()
    recording.origin, recording.name = RECORDED, "<script>alert(1)</script>"
    text = banners(open_page("Dashboard", recording))
    assert "RECORDED" in text
    assert "<script>" not in text and "&lt;script&gt;" in text


def test_eeg_has_no_spike_analysis(open_page, recordings):
    app = open_page("Spike Analysis", recordings["eeg"])
    assert any("switched off" in i.value for i in app.info)
    assert not app.metric


def test_demo_button_loads_a_labelled_recording(open_page):
    app = press(open_page("Dashboard"), "Load synthetic rhythms")
    assert app.session_state.library[1].origin == "synthetic"
    assert shown(app)["Channels"] == "8"


def test_dashboard_numbers_match_the_data(open_page, spike_recording):
    metrics = shown(open_page("Dashboard", spike_recording))
    assert metrics["Spikes"] == "52"
    assert metrics["Population rate (Hz)"] == "5.2"
    assert metrics["Active channels"] == "3"


def test_opening_a_cl1_file(open_page):
    app = open_page("Data Acquisition")
    app.text_input[0].set_value(f'"{SAMPLE_FILE}"').run()
    press(app, "Open")
    loaded = app.session_state.library[1]
    expected, _ = sample_spikes()
    assert loaded.spikes["channel"].tolist() == [c for _, c in expected]
    assert loaded.sampling_rate_hz == 25_000


def test_uploading_a_spike_table(open_page):
    app = open_page("Data Acquisition")
    app.file_uploader[0].upload(
        "spikes.csv", b"timestamp_s,channel\n0.5,3\n0.7,4\n", "text/csv"
    ).run()
    press(app, "Open")
    assert app.session_state.library[1].spikes["channel"].tolist() == [3, 4]


def test_failed_import_keeps_the_library(open_page, recordings):
    app = open_page("Data Acquisition", recordings["eeg"])
    app.text_input[0].set_value("missing.h5").run()
    press(app, "Open")
    assert any("no file" in i.value for i in app.info)
    assert len(app.session_state.library) == 1


@pytest.mark.parametrize("kind", [
    "Array with signal", "Spike times only", "Slow rhythms",
])
def test_generating_data(open_page, kind):
    app = open_page("Data Acquisition")
    next(r for r in app.radio if r.label == "Kind").set_value(kind).run()
    press(app, "Generate")
    assert app.session_state.library[1].origin == "synthetic"


def test_cleaning_makes_a_new_recording(open_page, recordings):
    app = open_page("Signal Analysis", recordings["eeg"])
    next(s for s in app.selectbox if s.label == "Filter").set_value(
        "bandpass"
    ).run()
    check(app)
    press(app, "Keep as a new recording")
    library = app.session_state.library
    assert library[1].history == []
    assert "bandpass filter" in library[2].history[0]


def test_detecting_spikes(open_page, recordings):
    bare = recordings["array"].select()
    bare.spikes = bare.spikes.iloc[:0]
    app = press(open_page("Spike Analysis", bare), "Detect spikes")
    found = len(app.session_state.library[2].spikes)
    assert found == pytest.approx(len(recordings["array"].spikes), rel=0.05)


def test_settings_change_the_analysis(open_page, recordings):
    app = open_page("Settings", recordings["eeg"])
    next(r for r in app.radio if "Mains" in r.label).set_value(60.0)
    press(app, "Save settings")
    assert app.session_state.settings.mains_hz == 60


def test_removing_a_recording(open_page, recordings):
    app = press(open_page("Settings", recordings["eeg"]), "Remove")
    assert not app.session_state.library


def test_report_is_prepared(open_page, recordings):
    app = press(open_page("Data Export", recordings["eeg"]),
                "Prepare report and package")
    _, _, images, report, package = app.session_state.prepared
    assert report.startswith(b"%PDF") and package.startswith(b"PK")
    assert "power_spectrum" in images


def test_live_acquisition_in_the_app(open_page):
    import time

    from neuroscope.ui import state
    app = open_page("Data Acquisition")
    next(s for s in app.selectbox if s.label == "Source").set_value(
        "Synthetic"
    ).run()
    monitor = state.live_monitor()
    try:
        press(app, "Start")
        end = time.monotonic() + 15
        while monitor.duration() < 1 and time.monotonic() < end:
            time.sleep(0.05)
        app.run()
        check(app)
        assert "SYNTHETIC" in banners(app)
        assert "Recorded" in shown(app)
        press(app, "Stop")
    finally:
        monitor.stop()
    press(app, "Analyse")
    assert app.session_state.library[1].duration_s >= 1


def test_the_guide_loads_a_demonstration(open_page):
    app = press(open_page("Guide"), "Load the example array")
    assert app.session_state.library[1].origin == "synthetic"
    assert app.session_state.library[1].duration_s == 20


def test_the_case_study_shows_its_result_and_its_source(open_page):
    from neuroscope.case_studies import eyes
    app = open_page("Case Study: Closing Your Eyes")
    found = eyes.published()
    assert shown(app)["Alpha rose in"] == (
        f"{found['rose']} of {found['people']} people"
    )
    text = " ".join(m.value for m in app.markdown)
    assert "physionet.org" in text and "Open Data Commons" in text
    assert "RECORDED" in banners(app)


def test_an_experiment_runs_and_shows_both_conditions(open_page):
    app = open_page("Experiment Builder")
    press(app, "Run experiment")
    plan, pair, tables = app.session_state.experiment
    assert set(pair) == {"closed loop", "control"}
    assert len(tables) == 2 * 10
    closed = float(shown(app)["Followed, closed loop"].rstrip(" %"))
    control = float(shown(app)["Followed, control"].rstrip(" %"))
    assert closed > control + 10
    assert "SYNTHETIC" in banners(app)


def test_an_impossible_plan_file_is_refused_with_a_message(open_page):
    from dataclasses import replace

    from neuroscope.core.experiment import ExperimentPlan
    plan = replace(ExperimentPlan(), stimulate_channels=(0,))
    app = open_page("Experiment Builder")
    app.file_uploader[0].upload(
        "plan.json", plan.to_json().encode(), "application/json"
    ).run()
    press(app, "Open plan")
    assert any("ground or reference" in i.value for i in app.info)
    assert "experiment" not in app.session_state


def test_a_saved_plan_can_be_opened_and_run(open_page):
    from dataclasses import replace

    from neuroscope.core.experiment import ExperimentPlan
    plan = replace(ExperimentPlan(), trigger_channels=(9,), min_gap_ms=300.0,
                   baseline_s=5.0, stimulation_s=5.0, recovery_s=0.0)
    app = open_page("Experiment Builder")
    app.file_uploader[0].upload(
        "plan.json", plan.to_json().encode(), "application/json"
    ).run()
    press(app, "Open plan")
    assert app.session_state.plan == plan
    next(s for s in app.slider if "Repeats" in s.label).set_value(1).run()
    press(app, "Run experiment")
    assert app.session_state.experiment[0] == plan


def test_the_experiment_pages_example_plans_are_valid():
    from neuroscope.integrations.cortical_labs import experiment as runs
    from neuroscope.ui.pages.experiment import EXAMPLES, NOTES
    assert set(EXAMPLES) == set(NOTES)
    for plan in EXAMPLES.values():
        runs.validate(plan)


@pytest.mark.parametrize("title", TITLES)
def test_pages_in_demo_mode(open_page, monkeypatch, title):
    monkeypatch.setenv("NEUROSCOPE_DEMO", "1")
    app = open_page(title)
    check(app)
    if title == "Data Acquisition":
        labels = [r.label for r in app.radio]
        assert "Kind" in labels
        assert not app.file_uploader and not app.text_input


def test_the_demo_keeps_little_in_memory(open_page, monkeypatch):
    monkeypatch.setenv("NEUROSCOPE_DEMO", "1")
    app = open_page("Data Acquisition")
    assert next(s for s in app.slider if "Duration" in s.label).max == 10
    for _ in range(3):
        press(app, "Generate")
    assert list(app.session_state.library) == [2, 3]


def test_the_demo_does_not_reach_devices_files_or_downloads(
    open_page, monkeypatch
):
    monkeypatch.setenv("NEUROSCOPE_DEMO", "1")
    forbidden = ("Start", "Open", "Download and open",
                 "Measure this person", "Download this person")
    for title in ("Data Acquisition", "Case Study: Closing Your Eyes",
                  "Experiment Builder"):
        app = open_page(title)
        assert not [b for b in app.button if b.label in forbidden], title
    app = open_page("Experiment Builder")
    engines = next(r for r in app.radio if r.label == "Run on")
    assert engines.options == ["NeuroScope model"]


def test_whole_app_with_navigation():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "neuroscope" / "app.py"),
                            default_timeout=60).run()
    check(app)
    assert app.get("component_instance")


def test_old_module_names_still_work(spikes):
    from neuroscope import analysis
    assert analysis.summarize_spikes(spikes)["event_count"] == 52
    assert analysis.synchronization_matrix(spikes).loc[1, 2] == (
        pytest.approx(1)
    )
    assert analysis.detect_bursts(spikes, 0.6).loc[0, "spike_count"] == 21
    for name, function in {
        "data_loader": "load_neural_file", "cl_adapter": "collect_cl_data",
        "cl1_recording": "load_cl1_recording", "live_monitor": "LiveMonitor",
        "spike_analysis": "detect_bursts",
        "network_analysis": "network_summary",
        "advanced_signal": "bandpass_filter",
        "electrode_map": "create_electrode_map",
        "neural_visualization": "create_neural_network",
        "preprocessing": "preprocess_spikes",
    }.items():
        module = __import__(f"neuroscope.{name}", fromlist=[function])
        assert callable(getattr(module, function)), name


def test_optional_packages_are_not_needed_to_start():
    """The app must start without the SDKs of the devices."""
    code = (
        "import sys\n"
        "for name in ('cl', 'zmq', 'explorepy'): sys.modules[name] = None\n"
        "import neuroscope.ui.shell, neuroscope.ui.pages.acquisition\n"
        "from neuroscope.integrations.sources import source_statuses\n"
        "print(len(source_statuses()))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "5", done.stderr
