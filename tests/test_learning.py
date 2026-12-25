"""The Neural Learning Lab, checked against answers that are known."""

import ast
import io
import json
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from neuroscope.__main__ import main
from neuroscope.learning import engine, files
from neuroscope.learning.behavior import tasks
from neuroscope.learning.culture import CultureSettings, LearningCulture
from neuroscope.learning.decoding import decode
from neuroscope.learning.experiments import OPEN_LOOP
from neuroscope.learning.experiments.associative import AssociativeSettings
from neuroscope.learning.experiments.habituation import HabituationSettings
from neuroscope.learning.program import as_script
from neuroscope.learning.protocol import Protocol, Timeline
from neuroscope.learning.recorded import align
from neuroscope.learning.responses import extract
from neuroscope.learning.sessions import History, Session, differing_settings
from neuroscope.learning.statistics import (
    compare,
    describe,
    holm,
    percent_change,
    ratio_interval,
    sign_flip,
)
from neuroscope.learning.stimuli import PATTERN_SETS, Stimulus, together

FIXED = CultureSettings(pairing=0, tiring=0, coupling=0)


@pytest.fixture(scope="module")
def habituation():
    return engine.run("habituation", cultures=6, seed=1)


@pytest.mark.parametrize("stimulus, message", [
    (Stimulus("", ((0, (9,)),), 1.0), "name"),
    (Stimulus("x", (), 1.0), "no electrodes"),
    (Stimulus("x", ((0, (4,)),), 1.0), "ground or reference"),
    (Stimulus("x", ((0, (9, 9)),), 1.0), "twice"),
    (Stimulus("x", ((0, (9,)),), 0.0), "current"),
    (Stimulus("x", ((0, (9,)),), float("nan")), "current"),
    (Stimulus("x", ((0, (9,)),), 9.5), "current"),
    (Stimulus("x", ((0, (9,)),), 1.0, 170), "multiple"),
    (Stimulus("x", ((0, (9,)),), 9.0, 400), "nC"),
])
def test_stimuli_outside_of_the_limits_are_refused(stimulus, message):
    with pytest.raises(ValueError, match=message):
        stimulus.check()


@pytest.mark.parametrize("key", OPEN_LOOP)
def test_both_groups_differ_only_in_the_treatment(key):
    experiment = OPEN_LOOP[key]
    found = experiment.protocols(experiment.settings(), 1)
    treated, control = found["treated"], found["control"]
    assert treated.phases[-1].end_s == control.phases[-1].end_s
    assert [(p.name, p.start_s) for p in treated.phases] == [
        (p.name, p.start_s) for p in control.phases]

    def tests(protocol):
        return [t for t in protocol.trials
                if protocol.phase(t.phase).kind == "probe"]
    assert tests(treated) == tests(control)
    assert Protocol.from_json(treated.to_json()) == treated


def test_the_unpaired_control_gets_as_many_pulses():
    found = OPEN_LOOP["associative"].protocols(AssociativeSettings(), 1)
    counts = {g: pd.Series([t.stimulus for t in p.trials]).value_counts()
              for g, p in found.items()}
    assert counts["treated"].to_dict() == counts["control"].to_dict()
    pairs = [t for t in found["control"].trials if t.phase == "pairing"]
    assert np.diff([t.time_s for t in pairs]).min() > 2


def test_impossible_protocols_are_refused():
    stimuli = {"A": together("A", (9,), 1.0)}
    with pytest.raises(ValueError, match="within"):
        Timeline("g", stimuli).block(
            "p", [(("A", 0.0), ("A", 0.005))], 1.0).done()
    with pytest.raises(ValueError, match="outside"):
        Timeline("g", stimuli).block(
            "p", [(("A", 1.0),)], 1.0).done()
    with pytest.raises(ValueError, match="minutes"):
        Timeline("g", stimuli).rest("p", 1e5).done()
    for text in ("", "[]", "{}", '{"neuroscope_protocol": 1}'):
        with pytest.raises(ValueError, match="not a protocol"):
            Protocol.from_json(text)


def spikes_after(culture, channels, time, where):
    culture.advance(time)
    culture.stimulate(channels, 2.0, time)
    times, electrodes = culture.advance(time + 0.06)
    return np.isin(electrodes, where).sum()


def test_only_close_pairs_link_two_stimuli():
    a, b = (10, 17, 18), (45, 46, 53)

    def after(gap, settings):
        total = 0
        for seed in range(6):
            culture = LearningCulture(settings, seed)
            for n in range(40):
                culture.advance(3 * n + 1)
                culture.stimulate(a, 2.0, 3 * n + 1)
                culture.advance(3 * n + 1 + gap)
                culture.stimulate(b, 2.0, 3 * n + 1 + gap)
            total += sum(spikes_after(culture, a, 200 + 40 * k, b)
                         for k in range(5))
        return total

    quiet = CultureSettings(rate_hz=0.05, bursts_per_minute=0)
    linked = after(0.03, quiet)
    assert linked > 5 * max(1, after(1.5, quiet))
    assert linked > 5 * max(1, after(0.03, replace(quiet, pairing=0)))


def test_culture_settings_are_checked():
    for wrong in ({"rate_hz": -1}, {"pairing": 2}, {"forget_s": float("nan")}):
        with pytest.raises(ValueError, match="between"):
            CultureSettings(**wrong).check()


def test_the_same_seed_gives_the_same_spikes():
    protocol = OPEN_LOOP["habituation"].protocols(HabituationSettings(), 1)
    first, again, other = (
        engine.simulate(protocol["treated"], CultureSettings(), s).spikes
        for s in (1, 1, 2))
    pd.testing.assert_frame_equal(first, again)
    assert len(first) != len(other)


def test_responses_count_only_what_follows_a_stimulus():
    protocol = Timeline("g", {"A": together("A", (9,), 1.0)}).block(
        "p", ["A"] * 3, 2.0).done()          # pulses at 1, 3 and 5 s
    recording = replace(
        engine.simulate(protocol, FIXED, 1),
        spikes=pd.DataFrame({
            # artifact, two answers, too late; nothing; one answer, ground
            "timestamp_s": [1.001, 1.010, 1.020, 1.5, 5.03, 5.031],
            "channel": [9, 9, 10, 9, 20, 0],
        }))
    found = extract(recording, protocol).trials
    assert found["spikes"].tolist() == [2, 0, 1]
    assert found["answering"].tolist() == [2, 0, 1]
    assert found["latency_ms"].iloc[0] == pytest.approx(15, abs=1e-6)
    assert np.isnan(found["latency_ms"].iloc[1])


def test_the_classifier_finds_a_difference_only_if_there_is_one():
    random = np.random.default_rng(0)
    labels = np.repeat(["a", "b", "c"], 30)
    noise = random.poisson(2.0, (90, 20))
    signal = noise.copy()
    for n, name in enumerate("abc"):
        signal[labels == name, n * 5:n * 5 + 5] += 4
    assert decode(signal, labels).accuracy > 0.95
    nothing = decode(noise, labels)
    assert abs(nothing.accuracy - 1 / 3) < 0.15
    assert nothing.p_value > 0.05
    assert nothing.confusion.sum(axis=1) == pytest.approx([1, 1, 1])
    with pytest.raises(ValueError):
        decode(noise[:30], labels[:30])


def test_statistics_against_scipy():
    x = np.random.default_rng(1).normal(1, 1, 12)
    found = describe(x)
    low, high = stats.t.interval(0.95, 11, x.mean(), stats.sem(x))
    assert (found["low"], found["high"]) == pytest.approx((low, high))
    exact = stats.permutation_test(
        (x,), np.mean, permutation_type="samples", n_resamples=np.inf).pvalue
    assert sign_flip(x) == pytest.approx(exact)


def test_holm_and_small_cases():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(holm([np.nan, 0.02])[0])
    assert holm([np.nan, 0.02])[1] == pytest.approx(0.02)
    assert sign_flip(np.ones(5)) == pytest.approx(2 / 32)
    assert percent_change([3.0, 1.0], [2.0, 0.0])[0] == pytest.approx(50)
    assert np.isnan(percent_change([3.0, 1.0], [2.0, 0.0])[1])
    one = compare("x", pd.Series([1.0]))
    assert np.isnan(one["p_value"]) and np.isnan(one["low"])


def test_chance_alone_is_rarely_a_result():
    random = np.random.default_rng(3)
    wrong = {True: 0, False: 0}
    for _ in range(300):
        a, b = pd.Series(random.normal(size=8)), pd.Series(random.normal(size=8))
        for paired in wrong:
            wrong[paired] += compare("x", a, b, paired)["p_value"] < 0.05
    assert all(count <= 27 for count in wrong.values())      # 15 expected


def test_retention_is_not_given_without_a_change():
    random = np.random.default_rng(2)
    change = random.normal(10, 1, 12)
    share, low, high = ratio_interval(change / 2, change)
    assert share == pytest.approx(0.5) and low <= 0.5 <= high
    assert np.isnan(ratio_interval(change, random.normal(0, 5, 12))[0])


@pytest.mark.parametrize("key", OPEN_LOOP)
def test_a_built_in_change_is_found(key):
    session = engine.run(key, cultures=8, seed=2)
    assert session.verdict == "changed", session.statement
    assert session.origin == "synthetic"


@pytest.mark.parametrize("key", OPEN_LOOP)
def test_nothing_is_found_in_a_culture_that_cannot_change(key):
    verdicts = [engine.run(key, cultures=6, seed=s, culture=FIXED).verdict
                for s in (1, 2)]
    assert "no change shown" in verdicts and verdicts.count("changed") == 0


@pytest.mark.parametrize("game", tasks.GAMES)
def test_games_are_learned_only_if_feedback_changes_something(game):
    # The double slit is the hardest one, because twelve electrons often look
    # like the wrong pattern. It needs the standard size.
    hard = game == "Double slit"
    settings = tasks.RewardSettings(game=game, sessions=3 if hard else 2)
    learned = engine.run("reward", settings, 10 if hard else 8, seed=1)
    fixed = engine.run("reward", replace(settings, learning=0.0, minutes=5.0),
                       cultures=8, seed=1)
    assert learned.verdict == "changed", learned.statement
    assert fixed.verdict != "changed", fixed.statement
    # Twins that cannot learn play the same game, whatever they feel.
    assert fixed.tests["difference"].iloc[0] == pytest.approx(0)


def test_random_feedback_is_as_much_as_honest_feedback():
    tables, _ = tasks.play(tasks.RewardSettings(minutes=10.0), 6, 1)
    history = tables["history"]
    counts = history[history["feedback"] != 0].groupby("group").size()
    assert counts["random feedback"] == counts["contingent"]
    good = history[history["feedback"] > 0].groupby("group").size() / counts
    assert abs(good["random feedback"] - good["contingent"]) < 0.08


def test_wrong_requests_are_refused():
    for wrong in ({"key": "nothing"}, {"cultures": 1}, {"seed": -1},
                  {"settings": AssociativeSettings()},
                  {"settings": HabituationSettings(repeats=0)},
                  {"culture": CultureSettings(rate_hz=20.0), "cultures": 40}):
        with pytest.raises(ValueError):
            engine.run(**{"key": "habituation", **wrong})


def test_a_session_survives_saving_and_repeats_exactly(habituation, tmp_path):
    history = History(tmp_path)
    history.add(habituation)
    (tmp_path / "broken.json").write_text("{")
    again = History(tmp_path)
    assert again.problems == ["broken.json"]
    session = again.get(habituation.key)
    assert session.statement == habituation.statement
    pd.testing.assert_frame_equal(
        session.tables["trials"], habituation.tables["trials"],
        check_dtype=False, rtol=1e-4)
    assert engine.repeat(session).statement == habituation.statement
    again.remove(habituation.key)
    assert not list(tmp_path.glob(f"{habituation.key}*"))


def test_the_zip_is_complete_and_opens_again(habituation):
    data = files.session_zip(habituation)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        settings = json.loads(archive.read("settings.json"))
        script = next(n for n in names if n.endswith(".py"))
        ast.parse(archive.read(script))
        assert b"is_simulator" in archive.read(script)
    assert {"README.txt", "tests.csv", "protocols/treated.json",
            "example/control.npz", "tables/trials.csv"} <= names
    assert settings["seed"] == 1 and settings["origin"] == "synthetic"
    assert files.open_session(data).key == habituation.key
    for wrong in (b"", b"PK123", b"{}", b"[1]"):
        with pytest.raises(ValueError, match="not a session"):
            files.open_session(wrong)


def test_a_key_cannot_leave_the_folder(habituation):
    text = habituation.to_json().replace(habituation.key, "../../evil")
    with pytest.raises(ValueError):
        Session.from_json(text)


def test_sessions_name_what_differs(habituation):
    other = replace(habituation, key="other", seed=9)
    assert list(differing_settings([habituation, other]).index) == ["seed"]


@pytest.mark.parametrize("key", OPEN_LOOP)
def test_every_program_stops_at_a_device(key):
    experiment = OPEN_LOOP[key]
    for protocol in experiment.protocols(experiment.settings(), 1).values():
        text = as_script(protocol, experiment.title)
        ast.parse(text)
        assert text.index("is_simulator") < text.index("neurons.stim(")
        assert "raise SystemExit" in text


def as_recorded(protocol, seed=1, start=2.0, late=0.004):
    """What a device would have saved: later, and one row for each electrode."""
    recording = engine.simulate(protocol, CultureSettings(), seed)
    rows = [(t + start + late, "stimulation", c)
            for t, group, _, _ in protocol.pulses() for c in group]
    spikes = recording.spikes.assign(
        timestamp_s=lambda t: t["timestamp_s"] + start + late)
    return replace(
        recording, origin="simulated", spikes=spikes,
        source=f"test {protocol.group}"[:4],
        events=pd.DataFrame(rows, columns=["timestamp_s", "event", "channel"]),
        stated_duration_s=protocol.duration_s + start + 1)


def test_a_recording_finds_its_protocol():
    settings = HabituationSettings(repeats=20, rest_s=30.0)
    protocols = OPEN_LOOP["habituation"].protocols(settings, 1)
    runs, plain = [], []
    for protocol in protocols.values():
        for seed in range(3):
            recording = as_recorded(protocol, seed)
            fitted = align(recording, protocol)
            shift = np.subtract([t.time_s for t in fitted.trials],
                                [t.time_s for t in protocol.trials])
            assert shift == pytest.approx(np.full(len(shift), 2.004))
            runs.append((fitted, recording))
            plain.append(extract(engine.simulate(
                protocol, CultureSettings(), seed), protocol))
    session = engine.analyse("habituation", settings, runs)
    assert session.origin == "simulated" and not engine.can_repeat(session)
    assert session.tables["trials"]["spikes"].tolist() == [
        n for p in plain for n in p.trials["spikes"]]
    with pytest.raises(ValueError, match="own cultures"):
        engine.repeat(session)


def test_recordings_that_do_not_fit_are_refused():
    protocol = OPEN_LOOP["habituation"].protocols(
        HabituationSettings(repeats=20, rest_s=30.0), 1)["treated"]
    good = as_recorded(protocol)
    late = good.events.copy()
    late.loc[30:, "timestamp_s"] += 0.5
    moved = good.events.copy()
    moved.loc[0, "channel"] = 60
    for wrong, message in (
        (replace(good, events=good.events.iloc[:-1]), "pulses"),
        (replace(good, events=late), "off"),
        (replace(good, events=moved), "other electrodes"),
        (replace(good, stated_duration_s=good.spikes["timestamp_s"].max()
                 - 40, spikes=good.spikes[good.spikes["timestamp_s"] < 100]),
         "ends"),
        (replace(good, events=None), "0 pulses"),
    ):
        with pytest.raises(ValueError, match=message):
            align(wrong, protocol)


def test_simulated_and_recorded_cultures_are_not_mixed():
    settings = HabituationSettings(repeats=20, rest_s=30.0)
    protocols = OPEN_LOOP["habituation"].protocols(settings, 1)
    first = as_recorded(protocols["treated"])
    second = replace(as_recorded(protocols["control"]), origin="recorded")
    with pytest.raises(ValueError, match="different sources"):
        engine.analyse("habituation", settings, [
            (protocols["treated"], first), (protocols["control"], second)])
    with pytest.raises(ValueError, match="treated"):
        engine.analyse("habituation", settings, [
            (protocols["control"], second)])


def test_the_command_line(tmp_path, capsys):
    assert main(["learn", "--list"]) == 0
    listed = capsys.readouterr().out
    assert all(key in listed for key in engine.EXPERIMENTS)
    assert main(["learn", "habituation", "--cultures", "2", "--set",
                 "repeats=10", "-o", str(tmp_path)]) == 0
    assert "Result:" in capsys.readouterr().out
    saved = files.open_session(next(tmp_path.glob("*.zip")).read_bytes())
    assert saved.settings["repeats"] == 10
    for wrong in (["nothing"], ["reward", "--set", "game=Pong"],
                  ["reward", "--set", "sessions=x"], ["reward", "--set", "x"]):
        assert main(["learn", *wrong]) == 1
        assert capsys.readouterr().err


def test_every_pattern_set_can_be_used():
    for name in PATTERN_SETS:
        settings = OPEN_LOOP["pattern"].settings(patterns=name)
        OPEN_LOOP["pattern"].protocols(settings, 1)
