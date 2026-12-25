"""Tests for the CL1 HDF5 importer, on synthetic recordings."""

import io
import pickle

import h5py
import numpy as np
import pytest
import tables

from neuroscope.integrations.cortical_labs.cl1_recording import is_cl1_recording, load_cl1_recording
from make_synthetic_recording import (
    ABSOLUTE,
    RELATIVE,
    SAMPLE_FILE,
    START_TIMESTAMP,
    sample_spikes,
    waveform,
    write_recording,
)
from neuroscope.core.network_analysis import network_summary
from neuroscope.core.spike_analysis import (
    calculate_isi,
    detect_bursts,
    firing_rate_by_channel,
    waveform_features,
)

# Frames at 25,000 per second, so 2,500 frames are 0.1 s.
SPIKES = [(0, 0), (2_500, 63), (5_000, 7), (7_500, 7), (249_999, 12)]
SECONDS = [0.0, 0.1, 0.2, 0.3, 9.99996]
CHANNELS = [0, 63, 7, 7, 12]
DURATION = 250_000


@pytest.fixture
def path(tmp_path):
    return tmp_path / "SYNTHETIC.h5"


def check(spikes):
    np.testing.assert_allclose(spikes["timestamp_s"], SECONDS, atol=1e-12)
    assert spikes["channel"].tolist() == CHANNELS


def test_times_channels_and_metadata(path):
    write_recording(path, SPIKES, DURATION, stims=[(100, 5), (200, 6)])

    spikes, waveforms, metadata = load_cl1_recording(path)

    check(spikes)
    assert metadata["sampling_rate_hz"] == 25_000
    assert metadata["channel_count"] == 64
    assert metadata["duration_s"] == 10.0
    assert metadata["stim_count"] == 2
    assert metadata["application"]["label"].startswith("SYNTHETIC")
    assert metadata["simulator"] is False
    assert metadata["import_warnings"] == []

    assert len(waveforms) == 5
    assert waveforms[1]["channel"] == 63
    assert waveforms[1]["timestamp_s"] == pytest.approx(0.1)
    np.testing.assert_array_equal(waveforms[1]["samples"], waveform(51))


def test_absolute_timestamps_are_shifted_to_the_start(path):
    absolute = [(t + START_TIMESTAMP, c) for t, c in SPIKES]
    write_recording(path, absolute, DURATION, file_format=ABSOLUTE)

    spikes, _, metadata = load_cl1_recording(path)

    check(spikes)
    assert metadata["import_warnings"] == []


@pytest.mark.parametrize("offset", [0, START_TIMESTAMP])
def test_missing_timestamp_flag_is_worked_out_and_reported(path, offset):
    shifted = [(t + offset, c) for t, c in SPIKES]
    write_recording(path, shifted, DURATION, file_format=None)

    spikes, _, metadata = load_cl1_recording(path)

    check(spikes)
    assert "does not say" in metadata["import_warnings"][0]


def test_unsorted_spikes_keep_their_own_waveforms(path):
    write_recording(path, SPIKES[::-1], DURATION)

    spikes, waveforms, _ = load_cl1_recording(path)

    check(spikes)
    assert [w["channel"] for w in waveforms] == CHANNELS
    # Spike 4 in the file is the earliest one.
    np.testing.assert_array_equal(waveforms[0]["samples"], waveform(54))


def test_spikes_outside_the_recording_are_dropped_and_reported(path):
    outside = [(-10, 3), *SPIKES, (DURATION, 4)]
    write_recording(path, outside, DURATION)

    spikes, waveforms, metadata = load_cl1_recording(path)

    check(spikes)
    assert [w["channel"] for w in waveforms] == CHANNELS
    assert metadata["import_warnings"][0].startswith("2 of 7 spikes")


def test_wrong_timestamp_flag_fails_instead_of_giving_wrong_times(path):
    absolute = [(t + START_TIMESTAMP, c) for t, c in SPIKES]
    write_recording(path, absolute, DURATION, file_format=RELATIVE)

    with pytest.raises(ValueError, match="No spikes fall within"):
        load_cl1_recording(path)


def test_other_sampling_rate(path):
    write_recording(
        path, SPIKES, DURATION,
        frames_per_second=50_000, sampling_frequency=50_000
    )

    spikes, _, _ = load_cl1_recording(path)

    np.testing.assert_allclose(
        spikes["timestamp_s"], np.array(SECONDS) / 2, atol=1e-12
    )


def test_sampling_frequency_is_the_fallback_rate(path):
    write_recording(path, SPIKES, DURATION, frames_per_second=None)
    check(load_cl1_recording(path)[0])


def test_recording_with_raw_samples(path):
    write_recording(path, [(10, 1)], 1_000, include_raw_samples=True)
    assert len(load_cl1_recording(path)[0]) == 1


def test_spikes_without_waveforms(path):
    write_recording(path, SPIKES, DURATION, include_waveforms=False)

    spikes, waveforms, metadata = load_cl1_recording(path)

    check(spikes)
    assert waveforms == []
    assert "no spike waveforms" in metadata["import_warnings"][0]


def test_waveform_limit_keeps_every_spike(path):
    write_recording(path, SPIKES, DURATION)

    spikes, waveforms, metadata = load_cl1_recording(path, max_waveforms=2)

    check(spikes)
    assert [w["channel"] for w in waveforms] == [0, 63]
    assert "Only 2 of 5" in metadata["import_warnings"][0]


def test_unexpected_channel_is_reported(path):
    write_recording(path, [(1, 64)], DURATION)
    assert "Channel 64" in (
        load_cl1_recording(path)[2]["import_warnings"][0]
    )


@pytest.mark.parametrize("options, message", [
    ({"include_spikes": False}, "no spikes table"),
    ({"spikes": []}, "no detected spikes"),
    (
        {"frames_per_second": None, "sampling_frequency": None},
        "frames_per_second"
    ),
    ({"file_format": ABSOLUTE, "start_timestamp": None}, "start_timestamp"),
])
def test_unusable_recordings_are_explained(path, options, message):
    write_recording(
        path, **{"spikes": SPIKES, "duration_frames": DURATION, **options}
    )

    with pytest.raises(ValueError, match=message):
        load_cl1_recording(path)


def test_not_an_hdf5_file(path):
    path.write_text("timestamp_s,channel\n0.1,2\n")
    with pytest.raises(ValueError, match="could not be opened"):
        load_cl1_recording(path)
    with pytest.raises(ValueError, match="could not be opened"):
        load_cl1_recording(io.BytesIO(b"not hdf5"))
    with pytest.raises(ValueError, match="not found"):
        load_cl1_recording(path.with_name("missing.h5"))


def test_file_cannot_run_code(path, tmp_path):
    marker = tmp_path / "ran"

    class Harmful:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    write_recording(path, SPIKES, DURATION)
    with h5py.File(path, "a") as file:
        file.attrs["application"] = np.bytes_(
            pickle.dumps({"x": Harmful()}, protocol=0)
        )

    _, _, metadata = load_cl1_recording(path)

    assert metadata["application"] is None
    assert not marker.exists()


def test_file_names():
    assert is_cl1_recording("2024-12-19_12-24-35.443+10-00_recording.h5")
    assert is_cl1_recording("A.HDF5")
    assert not is_cl1_recording("spikes.csv")


def test_spikes_reach_the_analysis():
    """Compare every analysis with values known from the generator."""

    expected, _ = sample_spikes()
    spikes, waveforms, metadata = load_cl1_recording(SAMPLE_FILE)

    assert list(zip(
        np.round(spikes["timestamp_s"] * 25_000).astype(int),
        spikes["channel"]
    )) == expected

    rates = firing_rate_by_channel(spikes, metadata["duration_s"])
    rates = rates.set_index("channel")
    for channel in rates.index:
        count = sum(c == channel for _, c in expected)
        assert rates.loc[channel, "rate_hz"] == pytest.approx(count / 20)

    own = [t for t, c in expected if c == 8]
    isi = calculate_isi(spikes)
    np.testing.assert_allclose(
        isi.loc[isi["channel"] == 8, "isi_ms"], np.diff(own) / 25, atol=1e-6
    )

    bursts = detect_bursts(spikes)
    for burst_s in (2, 6, 10, 14, 18):
        for channel in range(8, 16):
            assert (
                (bursts["channel"] == channel)
                & (bursts["start_s"] <= burst_s + 0.01)
                & (bursts["end_s"] >= burst_s + 0.1)
                & (bursts["spike_count"] >= 6)
            ).any()

    assert network_summary(spikes)["total_spikes"] == len(expected)
    assert len(waveform_features(waveforms)) == len(expected)


def test_synthetic_file_has_the_sdk_table_layout():
    writer = pytest.importorskip("cl._sim._recording_writer")

    with tables.open_file(str(SAMPLE_FILE)) as file:
        for name, row in (
            ("spikes", writer.SpikeRow), ("stims", writer.StimRow)
        ):
            assert (
                file.get_node("/", name).dtype
                == tables.Description(row.columns)._v_dtype
            )


def test_matches_the_official_reader_on_an_sdk_recording(tmp_path):
    """Record with the official simulator and compare with its reader."""

    cl = pytest.importorskip("cl")

    with cl.open() as neurons:
        recording = neurons.record(
            file_location=str(tmp_path), stop_after_seconds=2
        )
        recording.wait_until_stopped()
        path = recording.file["path"]

    spikes, waveforms, metadata = load_cl1_recording(path)

    with cl.RecordingView(path) as view:
        rows = view.spikes[:]
        rate = view.attributes["frames_per_second"]

    rows = rows[np.lexsort((rows["channel"], rows["timestamp"]))]
    assert len(rows) > 0
    np.testing.assert_allclose(
        spikes["timestamp_s"], rows["timestamp"] / rate, atol=1e-12
    )
    np.testing.assert_array_equal(spikes["channel"], rows["channel"])
    np.testing.assert_array_equal(
        [w["samples"] for w in waveforms], rows["samples"]
    )
    assert metadata["simulator"] is True
    assert metadata["duration_s"] == 2.0
    assert metadata["import_warnings"] == []
