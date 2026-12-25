"""CSV and TSV files: units, layouts and damaged rows."""

import io

import numpy as np
import pandas as pd
import pytest

from neuroscope.integrations.files import load_neural_file

from neuroscope.integrations.offline import open_table

RATE = 1000


def as_file(frame, name="recording.csv"):
    file = io.BytesIO(frame.to_csv(index=False).encode())
    file.name = name
    return file


@pytest.mark.parametrize("unit, factor", [
    ("seconds", 1), ("milliseconds", 1e3), ("microseconds", 1e6),
    ("samples", 25000),
])
def test_every_offered_unit_converts_to_seconds(unit, factor):
    frame = pd.DataFrame(
        {"timestamp": [0, 1 * factor, 3 * factor], "channel": [1, 2, 3]}
    )
    data, _ = load_neural_file(
        as_file(frame), time_unit=unit, sampling_rate_hz=25000
    )
    assert data["timestamp_s"].tolist() == pytest.approx([0, 1, 3])


@pytest.mark.parametrize("rate", [None, 0, -5, float("nan")])
def test_samples_need_a_valid_sampling_rate(rate):
    frame = pd.DataFrame({"timestamp": [0, 1], "channel": [1, 2]})
    with pytest.raises(ValueError, match="sampling rate"):
        load_neural_file(
            as_file(frame), time_unit="samples", sampling_rate_hz=rate
        )


def test_marking_a_plain_spike_list_as_voltage_is_refused(spikes):
    with pytest.raises(ValueError, match="[Vv]oltage column"):
        load_neural_file(as_file(spikes), content="continuous")


def voltage(channels=(5, 6), samples=500):
    t = np.arange(samples) / RATE
    return pd.concat([
        pd.DataFrame({
            "timestamp_s": t, "channel": channel,
            "voltage": 20 * np.sin(2 * np.pi * 50 * t) + channel,
        })
        for channel in channels
    ])


def test_long_voltage_table():
    recording = open_table(as_file(voltage()))
    assert not recording.has_spikes
    assert recording.channel_ids == [5, 6]
    assert recording.sampling_rate_hz == pytest.approx(RATE)
    assert recording.signals.shape == (500, 2)
    assert recording.signals[0].tolist() == [5, 6]
    assert recording.origin == "unknown"
    assert any("voltage unit" in w for w in recording.warnings)


def test_wide_voltage_table():
    t = np.arange(100) / RATE
    frame = pd.DataFrame({"time": t * 1000, "ch3": t, "ch12": -t})
    recording = open_table(as_file(frame), time_unit="milliseconds")
    assert recording.channel_ids == [3, 12]
    assert recording.sampling_rate_hz == pytest.approx(RATE)
    np.testing.assert_allclose(recording.channel_signal(12), -t, atol=1e-6)


def test_missing_samples_stay_visible():
    frame = voltage((5,)).drop(index=[10, 11])
    recording = open_table(as_file(frame))
    assert recording.missing_samples == 2
    assert len(recording.signals) == 500
    assert any("missing" in w for w in recording.warnings)


def test_repeated_samples_are_refused():
    frame = pd.concat([voltage((5,)), voltage((5,)).head(1)])
    with pytest.raises(ValueError, match="share their time"):
        open_table(as_file(frame))


def test_uneven_samples_are_refused():
    times = np.cumsum(np.random.default_rng(0).uniform(0.5, 1.5, 50))
    with pytest.raises(ValueError, match="evenly"):
        open_table(as_file(pd.DataFrame({"time": times, "a": times})))


def test_stated_rate_must_match_the_times():
    with pytest.raises(ValueError, match="time unit"):
        open_table(as_file(voltage()), sampling_rate_hz=25_000)


def test_bad_spike_rows_are_reported():
    frame = pd.DataFrame({
        "timestamp_s": [0.1, "x", 0.3], "channel": [1, 2, 3],
    })
    recording = open_table(as_file(frame))
    assert len(recording.spikes) == 2
    assert any("1 rows" in w for w in recording.warnings)


@pytest.mark.parametrize("content", ["", "timestamp_s,channel\n", "a\n1\n"])
def test_useless_files_are_explained(content):
    file = io.BytesIO(content.encode())
    file.name = "x.csv"
    with pytest.raises(ValueError):
        open_table(file)
