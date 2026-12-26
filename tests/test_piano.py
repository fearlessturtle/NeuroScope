"""The networks at the piano: learning, sleep, slopes, sound and the page."""

import json

import numpy as np
import pandas as pd
import pytest

from neuroscope.__main__ import main
from neuroscope.core.recording import MEA, SYNTHETIC, Recording
from neuroscope.learning.piano import culture, network, performance, score
from neuroscope.ui.pages.lab_piano import verdict


@pytest.fixture(scope="module")
def played():
    return culture.practise(culture.Practice(cultures=8))


@pytest.fixture(scope="module")
def composer():
    return network.train()


def test_the_score():
    hand, bass, tune = score.right_hand(), score.bass(), score.tune()
    assert len(hand) == len(bass) == len(tune) == 144
    assert [score.name(n) for n in hand[:3]] == ["G#3", "C#4", "E4"]
    assert [score.name(n) for n in bass[0]] == ["C#2", "C#3"]
    assert score.name(tune[4 * 12 + 9]) == "G#4"
    assert score.number("A4") == 69


def test_senses_determine_the_right_key():
    pulses = culture.sense(np.arange(len(culture.PHRASE)))
    assert (pulses > 0).sum(1).tolist() == [2] * len(culture.PHRASE)
    meaning = {}
    for row, note in zip(pulses, culture.PHRASE):
        assert meaning.setdefault(row.tobytes(), note) == note


def test_only_honest_feedback_teaches(played):
    start, end = (played.level(culture.ASLEEP, last).mean()
                  for last in (False, True))
    assert end > start + 30
    for useless in (culture.RANDOM, culture.NONE):
        assert played.level(useless).mean() < 20
    assert "8 of 8" in verdict(played)


def test_sleep_keeps_what_was_learned(played):
    assert played.kept(culture.ASLEEP) > played.kept(culture.AWAKE) + 5
    no_sleep = culture.practise(culture.Practice(
        lessons=2, rounds=5, sleep_s=0, cultures=2))
    assert no_sleep.sleep == [] and "Nobody slept" in verdict(no_sleep)


def test_sleep_is_silent_between_the_waves(played):
    times = np.array([f["time_s"] for f in played.sleep])
    assert (times % culture.WAVE_S >= culture.WAVE_S - culture.UP_S
            - 1e-6).all()
    assert times.max() < played.practice.sleep_s


def test_the_same_seed_gives_the_same_practice():
    plan = culture.Practice(lessons=2, rounds=5, cultures=2, sleep_s=5)
    a, b = culture.practise(plan), culture.practise(plan)
    pd.testing.assert_frame_equal(a.scores, b.scores)
    assert a.sleep == b.sleep


@pytest.mark.parametrize("wrong", [
    {"lessons": 1}, {"rounds": 0}, {"sleep_s": -1}, {"cultures": 1},
    {"learning": 1},
])
def test_impossible_practice(wrong):
    with pytest.raises(ValueError, match="must be between"):
        culture.practise(culture.Practice(**wrong))


def test_backpropagation_agrees_with_measured_slopes():
    rng = np.random.default_rng(0)
    words = network.Words.of_the_sonata()
    weights = network.start(words, 5, rng)
    place = np.arange(7)[:, None] + [[0, 40]]
    x = words.inputs(words.piece[place - 1], place)
    y = words.piece[place]
    _, slope = network.learn_from(weights, x, y)
    step = 1e-5
    for name, values in weights.items():
        for _ in range(4):
            at = tuple(rng.integers(0, n) for n in values.shape)
            kept, both = values[at], []
            for change in (step, -step):
                values[at] = kept + change
                both.append(network.learn_from(weights, x, y)[0])
            values[at] = kept
            assert slope[name][at] == pytest.approx(
                (both[0] - both[1]) / (2 * step), abs=1e-6), name


def test_it_learns_the_sonata_and_composes(composer):
    untrained = network.train(1).accuracy()
    learned = composer.accuracy()
    assert min(learned.values()) > 90 and untrained["hand"] < 50
    assert composer.errors[-1] < 0.1 * composer.errors[0]
    careful, bold = (
        np.mean([composer.new_bars(composer.compose(16, freedom, seed))
                 for seed in range(4)]) for freedom in (0.5, 2.0))
    assert careful < 25 < bold
    assert (composer.compose(4, 1, 3) == composer.compose(4, 1, 3)).all()


def test_notes_of_the_sonata_itself(composer):
    words = composer.words
    notes = composer.notes(words.piece)
    assert composer.new_bars(words.piece) == 0
    assert sum(n[3] == "hand" for n in notes) == 144
    assert [n[2] for n in notes if n[0] == 0 and n[3] == "bass"] == [37, 49]


def test_impossible_wishes(composer):
    for wrong in ({"bars": 0}, {"freedom": 0}):
        with pytest.raises(ValueError):
            composer.compose(**wrong)
    for wrong in ({"passes": 0}, {"hidden": 1}):
        with pytest.raises(ValueError):
            network.train(**wrong)


def recording(rows):
    return Recording(
        name="r", source="test", origin=SYNTHETIC, modality=MEA,
        spikes=pd.DataFrame(rows, columns=["timestamp_s", "channel"]))


def test_a_recording_chooses_among_the_notes_of_the_chord():
    # one electrode at a time, a pause of three seconds, and again
    rows = [((n + 0.5) * score.STEP_S + (3 if n > 5 else 0), n % 3)
            for n in range(12)]
    heard = performance.play_recording(recording(rows))
    chord = set(score.right_hand()[:3])
    assert {n[2] for n in heard.notes[:6]} == chord
    assert len(heard.notes) == 12
    (start, end), = heard.asleep
    assert end - start == pytest.approx(3 + score.STEP_S)


@pytest.mark.parametrize("rows, message", [
    ([], "no spikes"), ([(0.1, 1), (0.2, 2)], "three active"),
    ([(99.0, 1)], "in this part"),
])
def test_recordings_that_cannot_play(rows, message):
    with pytest.raises(ValueError, match=message):
        performance.play_recording(recording(rows))


def test_sound_has_the_right_pitch():
    wave = performance.sound([(0.0, 0.3, 69, "hand")])
    assert np.abs(wave).max() == pytest.approx(0.9)
    strength = np.abs(np.fft.rfft(wave))
    hz = np.fft.rfftfreq(len(wave), 1 / performance.RATE)
    assert hz[strength.argmax()] == pytest.approx(440, abs=1)
    assert not performance.sound([]).any()


def test_the_command_writes_both_networks(tmp_path, capsys):
    path = tmp_path / "piano.json"
    assert main(["piano", "-o", str(path)]) == 0
    data = json.loads(path.read_text())
    assert data["origin"] == "synthetic" and data["sleep"]
    assert set(data["takes"]) == {"before", "after"}
    assert set(data["composer"]["weights"]) >= {"in", "again", "hand_out"}
    assert "sleep" in capsys.readouterr().out


def test_the_page_with_and_without_a_recording(open_page, mea):
    from test_pixel import explained

    for recordings in ((), (mea,)):
        app = open_page("Neurons at the Piano", *recordings)
        assert not app.exception and not app.error
        titles = [json.loads(c.proto.spec)["layout"]["title"]["text"]
                  for c in app.get("plotly_chart")]
        assert ("What the recording played" in titles) == bool(recordings)
        for name in titles + [m.label for m in app.metric]:
            assert explained(name), name
        assert any("No living cells" in i.value for i in app.info)
