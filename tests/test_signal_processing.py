import numpy as np
import pytest

from neuroscope.core import signal_processing as sp
from neuroscope.core.cleaning import CleaningSteps, clean
from neuroscope.integrations.synthetic import synthetic_mea

RATE = 1000.0
T = np.arange(5000) / RATE


def sine(hz, size=1.0):
    return size * np.sin(2 * np.pi * hz * T)


def size_at(signal, hz):
    """Amplitude of one frequency, away from the edges."""
    middle = np.asarray(signal).ravel()[500:4500]
    wave = np.exp(-2j * np.pi * hz * T[500:4500])
    return 2 * abs(np.mean(middle * wave))


@pytest.mark.parametrize("kind, low, high, kept, removed", [
    ("lowpass", None, 40, 10, 150),
    ("highpass", 40, None, 150, 10),
    ("bandpass", 20, 60, 35, 200),
])
def test_filters_keep_and_remove(kind, low, high, kept, removed):
    mixed = sine(kept) + sine(removed)
    result = sp.filter_signals(mixed, RATE, kind, low, high)
    assert size_at(result, kept) == pytest.approx(1, abs=0.05)
    assert size_at(result, removed) < 0.01


def test_filter_does_not_shift_time():
    pulse = np.zeros(2001)
    pulse[1000] = 1
    result = sp.filter_signals(pulse, RATE, "lowpass", high_hz=50)
    assert np.argmax(result) == 1000


@pytest.mark.parametrize("low, high", [
    (0, 10), (50, 20), (10, 500), (10, 900), (-1, 10),
])
def test_impossible_cutoffs_are_refused(low, high):
    with pytest.raises(ValueError):
        sp.filter_signals(sine(5), RATE, "bandpass", low, high)


def test_notch_removes_mains_and_harmonics_only():
    mixed = sine(20) + sine(50) + sine(100)
    result = sp.notch_filter(mixed, RATE, 50, harmonics=2)
    assert size_at(result, 50) < 0.05
    assert size_at(result, 100) < 0.05
    assert size_at(result, 20) == pytest.approx(1, abs=0.03)


def test_missing_samples_are_refused_not_spread():
    signal = sine(5)
    signal[10] = np.nan
    with pytest.raises(ValueError, match="[Mm]issing|finite|NaN"):
        sp.filter_signals(signal, RATE, "lowpass", high_hz=50)


def test_common_reference_removes_shared_noise():
    random = np.random.default_rng(0)
    own = random.normal(size=(5000, 8))
    shared = random.normal(size=(5000, 1)) * 10
    result = sp.common_reference(own + shared)
    assert result.std() < 1.2


def test_baseline_and_normalization():
    drift = sine(10) + 5 + 2 * T
    assert abs(sp.correct_baseline(drift, "linear").mean()) < 1e-9
    scaled = sp.normalize(drift, "zscore")
    assert scaled.std() == pytest.approx(1)
    flat = sp.normalize(np.ones((100, 1)), "zscore")
    assert np.isfinite(flat).all()


def test_downsampling_does_not_fold_high_frequencies():
    result, rate = sp.downsample(sine(5) + sine(430), RATE, 100)
    assert rate == 100
    times = np.arange(len(result)) / rate
    folded = 2 * abs(np.mean(
        result.ravel()[50:450] * np.exp(-2j * np.pi * 30 * times[50:450])
    ))
    assert folded < 0.01


def test_artifacts_are_found_and_spikes_are_kept():
    recording = synthetic_mea(10, 8, artifacts=5, seed=3)
    found = sp.detect_artifacts(recording.signals, 25_000)
    truth = recording.source_metadata["ground_truth"]["artifacts"]
    for item in truth:
        first = int(item["start_s"] * 25_000)
        assert found.mask[first + 50:first + 400, item["channel"]].all()
    spike_samples = (
        recording.spikes["timestamp_s"].to_numpy() * 25_000
    ).round().astype(int)
    marked = found.mask[spike_samples, recording.spikes["channel"]]
    assert marked.mean() < 0.02


def test_flat_stretches_are_artifacts():
    signal = np.random.default_rng(0).normal(size=(5000, 1))
    signal[1000:1100] = 0.5
    assert sp.detect_artifacts(signal, RATE).mask[1005:1095].all()


def test_removing_artifacts_draws_a_line():
    signal = np.arange(100, dtype=float)[:, None]
    signal[40:50] = 1000
    mask = signal > 500
    result = sp.remove_artifacts(signal, mask)
    np.testing.assert_allclose(result[:, 0], np.arange(100))


def test_cleaning_chain_notes_every_step(mea):
    steps = CleaningSteps(
        remove_artifacts="interpolate", baseline="median",
        reference="median", notch_hz=50, filter_kind="lowpass", high_hz=100,
        target_rate_hz=500, normalize="robust",
    )
    result = clean(mea, steps)
    assert len(result.history) == 7
    assert result.sampling_rate_hz == 500
    assert result.duration_s == mea.duration_s
    assert "no unit" in result.units
    assert result.origin == mea.origin
    assert mea.history == [] and mea.sampling_rate_hz == 25_000


def test_cleaning_with_gaps_asks_to_fill_them(eeg):
    broken = eeg.with_signals(eeg.signals.copy(), "copy")
    broken.signals[100:102, 0] = np.nan
    with pytest.raises(ValueError, match="Fill short gaps"):
        clean(broken, CleaningSteps(baseline="mean"))
    fixed = clean(broken, CleaningSteps(fill_gaps_ms=20, baseline="mean"))
    assert fixed.missing_samples == 0


def test_reference_leaves_ground_electrodes_out(mea):
    recording = mea.select()
    recording.channel_metadata = recording.channel_metadata.copy()
    recording.channel_metadata.loc[0, "role"] = "ground"
    result = clean(recording, CleaningSteps(reference="median"))
    np.testing.assert_allclose(result.signals[:, 0], mea.signals[:, 0])
    assert not np.allclose(result.signals[:, 1], mea.signals[:, 1])
