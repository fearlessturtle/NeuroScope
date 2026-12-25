import numpy as np
import pandas as pd
import pytest

from neuroscope.core.recording import (
    RECORDED,
    SIMULATED,
    SYNTHETIC,
    UNKNOWN,
    Recording,
    interpolate_missing,
)


def make(signals=None, **more):
    return Recording(**{
        "name": "x", "source": "test", "signals": signals,
        "sampling_rate_hz": 100.0, **more,
    })


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf")])
def test_invalid_sampling_rates(rate):
    with pytest.raises(ValueError, match="sampling rate"):
        make(np.zeros((10, 1)), sampling_rate_hz=rate)


@pytest.mark.parametrize("signals", [
    np.zeros(5), np.zeros((0, 2)), np.zeros((5, 0)),
])
def test_invalid_signal_shapes(signals):
    with pytest.raises(ValueError):
        make(signals)


def test_channel_identifiers_must_fit():
    with pytest.raises(ValueError):
        make(np.zeros((5, 2)), channel_ids=[1])
    with pytest.raises(ValueError):
        make(np.zeros((5, 2)), channel_ids=[1, 1])


def test_only_a_device_recording_counts_as_real():
    assert make(origin=RECORDED).is_real
    for origin in (SYNTHETIC, SIMULATED, UNKNOWN):
        assert not make(origin=origin).is_real
    with pytest.raises(ValueError):
        make(origin="biological")


def test_selection_keeps_signals_and_spikes_aligned(mea):
    part = mea.select([3, 5], 1.0, 2.0)
    assert part.channel_ids == [3, 5]
    assert part.duration_s == 1.0
    assert part.signal_start_s == pytest.approx(1.0)
    assert set(part.spikes["channel"]) <= {3, 5}
    assert part.spikes["timestamp_s"].between(1, 2).all()
    first = int(round(1.0 * mea.sampling_rate_hz))
    np.testing.assert_array_equal(part.signals[0], mea.signals[first, [3, 5]])
    assert "selected" in part.history[-1]
    assert mea.history == []


def test_selection_rejects_bad_input(mea):
    with pytest.raises(ValueError, match="not in this recording"):
        mea.select([999])
    with pytest.raises(ValueError, match="after the start"):
        mea.select(start_s=2, end_s=1)
    with pytest.raises(ValueError):
        mea.select(start_s=100, end_s=101)


def test_only_short_gaps_are_filled():
    values = np.arange(100, dtype=float)[:, None]
    values[10:12] = np.nan
    values[50:60] = np.nan
    filled = interpolate_missing(make(values), 0.05)
    np.testing.assert_allclose(filled.signals[10:12, 0], [10, 11])
    assert filled.missing_samples == 10


def test_duration_of_a_spike_list_is_marked_as_an_estimate():
    spikes = pd.DataFrame({"timestamp_s": [1.0, 4.0], "channel": [0, 0]})
    recording = make(spikes=spikes)
    assert recording.duration_s == 3.0
    assert recording.duration_is_estimated


def test_spikes_cannot_be_resolved_in_eeg_or_slow_signals(eeg, mea):
    assert mea.can_resolve_spikes
    assert not eeg.can_resolve_spikes
    assert not make(np.zeros((10, 1))).can_resolve_spikes
