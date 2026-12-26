"""The pages of the Neural Learning Lab, with real sessions in them."""

import re

import pytest

from neuroscope.integrations.cortical_labs import learning_run
from neuroscope.learning import engine
from neuroscope.learning.behavior.maze import Maze
from neuroscope.learning.behavior.tasks import RewardSettings
from neuroscope.learning.experiments.synchronization import (
    SynchronizationSettings,
)
from neuroscope.learning.sessions import History, default_folder
from neuroscope.ui.learning import openloop
from neuroscope.ui.learning.common import PAGE_OF
from neuroscope.ui.learning.jobs import Job
from neuroscope.ui.pages import lab_docs

VIEWS = [openloop.RESULT, openloop.EACH, openloop.PLACES, openloop.SPACE,
         openloop.NUMBERS, openloop.DEVICE, openloop.SAVE]
SMALL = {
    "synchronization": SynchronizationSettings(quiet_s=40.0),
    "reward": RewardSettings(minutes=2.0, sessions=2),
}


@pytest.fixture(scope="module")
def sessions():
    found = {k: engine.run(k, SMALL.get(k), cultures=2, seed=3)
             for k in engine.EXPERIMENTS}
    for game in ("Tell shapes apart", "Unlock the qubit", Maze.name):
        found[game] = engine.run("reward", RewardSettings(
            game=game, minutes=5.0, sessions=2), cultures=2, seed=3)
    return found


@pytest.fixture
def saved(sessions):
    """The lab finds these sessions in its folder."""
    history = History(default_folder())
    for session in sessions.values():
        history.add(session)
    return history


def check(app):
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    return app


def finish(app, timeout_s=60):
    job = app.session_state["lab_job"]
    if job is not None:         # may finish before the page is drawn
        job.wait(timeout_s)
        assert not job.running, f"still running after {timeout_s} s"
    return check(app.run())


def button(app, label):
    return next(b for b in app.button if b.label == label)


def texts(app):
    return " ".join(m.value for m in (*app.markdown, *app.caption, *app.info,
                                      *app.warning))


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("key", [k for k in PAGE_OF if k != "reward"])
def test_every_view_of_an_experiment(open_page, saved, key, view):
    app = check(open_page(PAGE_OF[key]))
    app.radio(key=f"lab_{key}_view").set_value(view).run()
    check(app)
    asked = [i.value for i in app.info]
    if view == openloop.EACH and key == "synchronization":
        pass                 # only in the treated group
    assert not any("This session was made from" in i for i in asked)


def test_every_view_of_the_feedback_experiment(open_page, saved):
    from neuroscope.ui.pages import lab_reward as page
    app = check(open_page(PAGE_OF["reward"]))
    for view in (page.FEEDBACK, page.TRIALS, page.INSIDE, page.NUMBERS,
                 page.DEVICE, page.SAVE):
        app.radio(key="lab_reward_view").set_value(view).run()
        check(app)
        assert not [i for i in app.info if "failed" in i.value]


@pytest.mark.parametrize("task", [
    "Quantum: Double Slit", "Quantum: Unlock the Qubit", "Neural Navigation",
    "Pattern Discrimination",
])
def test_the_games_show_a_session_and_a_replay(open_page, saved, task):
    app = open_page("Neural Behavior Lab")
    app.radio(key="lab_task").set_value(task).run()
    check(app)
    assert "simulated" in texts(app)
    assert app.metric and app.get("component_instance")


def test_the_overview_shows_the_last_session(open_page, saved):
    app = check(open_page("Learning Overview"))
    shown = {m.label: m.value for m in app.metric}
    assert shown["Saved sessions"] == str(len(saved.all()))
    assert shown["Recording"] == "Not recording"
    assert "Last:" in shown["Current experiment"]


def test_running_an_experiment_from_the_page(open_page):
    app = open_page("Habituation")
    app.slider(key="lab_habituation_cultures").set_value(2).run()
    button(app, "Run the experiment").click().run()
    app = finish(app)
    assert any("Response" in m.value or "response" in m.value
               for m in app.markdown)
    found = History(default_folder()).all()
    assert [s.experiment for s in found] == ["habituation"]
    assert found[0].cultures == 2
    assert found[0].statement in [m.value for m in app.markdown]


def test_a_culture_that_cannot_change_can_be_chosen(open_page):
    app = open_page("Memory & Retention")
    app.multiselect(key="lab_retention_mechanisms").set_value([]).run()
    app.slider(key="lab_retention_cultures").set_value(2).run()
    button(app, "Run the experiment").click().run()
    finish(app)
    culture = History(default_folder()).all()[0].culture
    assert culture["pairing"] == culture["tiring"] == culture["coupling"] == 0


def test_impossible_settings_give_a_message_and_no_button(open_page):
    app = open_page("Memory & Retention")
    app.number_input(key="lab_retention_rest_s").set_value(3600.0)
    app.number_input(key="lab_retention_test_interval_s").set_value(60.0)
    app.number_input(key="lab_retention_tests").set_value(60).run()
    check(app)
    assert any("minutes" in i.value for i in app.info)
    assert "Run the experiment" not in [b.label for b in app.button]


def test_the_history_compares_and_deletes(open_page, saved):
    app = check(open_page("Experiment History"))
    before = len(saved.all())
    assert button(app, "Delete the session").disabled
    key = app.selectbox(key="lab_tidy").value
    app.checkbox(key=f"lab_sure_{key}").check().run()
    button(app, "Delete the session").click().run()
    check(app)
    left = {s.key for s in History(default_folder()).all()}
    assert len(left) == before - 1 and key not in left


def test_a_saved_session_can_be_opened(open_page, sessions):
    app = open_page("Experiment History")
    app.file_uploader(key="lab_session_file").upload(
        "s.json", sessions["habituation"].to_json().encode(),
        "application/json").run()
    button(app, "Add this session").click().run()
    check(app)
    assert History(default_folder()).get(sessions["habituation"].key)


def test_a_foreign_file_gives_a_message(open_page):
    app = open_page("Experiment History")
    app.file_uploader(key="lab_session_file").upload(
        "s.json", b"{}", "application/json").run()
    button(app, "Add this session").click().run()
    check(app)
    assert any("not a session" in i.value for i in app.info)


def test_the_demo_writes_nothing_and_opens_no_recordings(
    open_page, monkeypatch, sessions
):
    monkeypatch.setenv("NEUROSCOPE_DEMO", "1")
    app = open_page("Habituation")
    assert app.slider(key="lab_habituation_cultures").max == 10
    app.slider(key="lab_habituation_cultures").set_value(2).run()
    button(app, "Run the experiment").click().run()
    app = finish(app)
    assert not default_folder().exists()
    app.radio(key="lab_habituation_view").set_value(openloop.DEVICE).run()
    check(app)
    assert not app.file_uploader
    assert "Run through the CL API" not in [b.label for b in app.button]


def test_a_job_can_be_stopped_and_reports_errors():
    def endless(progress):
        while True:
            progress(0.5)

    job = Job("endless", "x", endless)
    job.stop()
    job.wait(5)
    assert not job.running and "stopped" in job.error

    def broken(progress):
        raise ValueError("a message for the user")

    job = Job("broken", "x", broken)
    job.wait(5)
    assert job.error == "a message for the user" and job.result is None


def test_every_document_is_there_and_opens(open_page):
    assert {p.name for p in lab_docs.FOLDER.glob("*.md")} == set(
        lab_docs.DOCUMENTS)
    for name in lab_docs.DOCUMENTS:
        app = open_page("Scientific Documentation")
        app.selectbox(key="lab_document").set_value(name).run()
        check(app)
        # no file links in the app
        for part in app.markdown:
            assert not re.search(r"\]\((?!https?://)", part.value), name


@pytest.mark.slow
@pytest.mark.skipif(not learning_run.simulator_available(),
                    reason="cl-sdk is not installed")
def test_an_experiment_goes_through_the_cl_simulator(open_page):
    from neuroscope.learning.experiments.habituation import (
        HabituationSettings,
    )
    session = engine.run("habituation", HabituationSettings(
        baseline_trials=3, slow_interval_s=2.0, repeats=10,
        fast_interval_s=1.0, test_trials=2, rest_s=5.0), cultures=2)
    History(default_folder()).add(session)
    app = open_page("Habituation")
    app.radio(key="lab_habituation_view").set_value(openloop.DEVICE).run()
    app.slider(key="lab_device_count").set_value(2).run()
    button(app, "Run through the CL API").click().run()
    app = finish(app, timeout_s=300)     # starts new processes, slow on Windows
    newest = History(default_folder()).all()[0]
    assert newest.origin == "simulated" and "CL1" in newest.source
    app.radio(key="lab_habituation_view").set_value(openloop.PLACES).run()
    check(app)
    assert any("made from recordings" in i.value for i in app.info)


@pytest.mark.skipif(not learning_run.simulator_available(),
                    reason="cl-sdk is not installed")
def test_spikes_for_the_simulator_have_waveforms():
    """Without them, the recorder of cl-sdk can stop, and its loop hangs."""
    from neuroscope.integrations.cortical_labs.learning_source import (
        LearningSource,
    )
    source = LearningSource(seed=1)
    source.open()
    spikes = source.read(0, 50_000).spikes
    assert spikes and all(s.samples is not None for s in spikes)
