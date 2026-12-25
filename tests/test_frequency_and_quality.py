import numpy as np
import pytest

from neuroscope.core import frequency as fq
from neuroscope.core.advanced_signal import spectral_analysis
from neuroscope.core.quality import quality_table


def sine(hz, rate, seconds, size=1.0):
    return size * np.sin(2 * np.pi * hz * np.arange(int(rate * seconds)) / rate)


@pytest.mark.parametrize("rate", [250, 1000, 25_000])
@pytest.mark.parametrize("hz", [2.0, 10.0, 40.0])
def test_dominant_frequency_at_any_sampling_rate(rate, hz):
    frequencies, power = fq.power_spectral_density(sine(hz, rate, 8), rate)
    assert fq.dominant_frequency(frequencies, power)[0] == pytest.approx(
        hz, abs=0.5
    )


def test_old_spectrum_function_no_longer_misses_slow_rhythms():
    result = spectral_analysis(sine(10, 25_000, 4), 25_000)
    assert result["dominant_frequency_hz"] == pytest.approx(10, abs=1)


def test_power_adds_up_to_the_variance():
    noise = np.random.default_rng(0).normal(0, 3, (60_000, 1))
    frequencies, power = fq.power_spectral_density(noise, 1000)
    assert np.trapezoid(power[:, 0], frequencies) == pytest.approx(9, rel=0.05)


def test_fft_shows_the_amplitude():
    frequencies, size = fq.amplitude_spectrum(sine(10, 500, 4, 7.0), 500)
    assert size.max() == pytest.approx(7, rel=0.01)
    assert frequencies[size[:, 0].argmax()] == 10


def test_band_power_lands_in_the_right_band():
    result = fq.frequency_summary(
        sine(10, 250, 20)[:, None], 250, [4], fq.bands_for("eeg")
    )
    table = result["bands"].set_index("band")
    assert table.loc["Alpha", "relative_power"] > 0.99
    assert table.loc["Alpha", "power"] == pytest.approx(0.5, rel=0.05)


def test_bands_that_cannot_be_measured_say_why():
    table = fq.band_availability(100, 1.0, fq.BANDS).set_index("band")
    assert table.loc["Alpha", "available"]
    assert "at least" in table.loc["Delta", "reason"]
    table = fq.band_availability(50, 60).set_index("band")
    assert "sampling rate" in table.loc["Gamma", "reason"]


def test_spike_band_only_for_arrays():
    assert "Spike band" in fq.bands_for("mea")
    assert "Spike band" not in fq.bands_for("eeg")


def test_spectrogram_follows_a_change():
    signal = np.concatenate([sine(5, 200, 10), sine(30, 200, 10)])
    frequencies, times, power = fq.spectrogram(signal, 200, 1.0)
    peaks = frequencies[power.argmax(axis=0)]
    assert np.allclose(peaks[times < 9], 5)
    assert np.allclose(peaks[times > 11], 30)
    with pytest.raises(ValueError, match="shorter"):
        fq.spectrogram(signal[:50], 200, 1.0)


@pytest.mark.parametrize("rate", [0, -5, float("nan")])
def test_invalid_rates(rate):
    with pytest.raises(ValueError):
        fq.power_spectral_density(np.zeros(100), rate)


def test_quality_names_every_problem():
    random = np.random.default_rng(0)
    rate = 1000
    data = random.normal(0, 5, (20_000, 6))
    data[:, 1] = 0
    data[:, 2] += sine(50, rate, 20, 40)
    data[:, 3] *= 10
    data[2000:6000, 4] += 500
    table = quality_table(data, rate, [10, 11, 12, 13, 14, 15], 50,
                          keep_spikes=False).set_index("channel")
    assert table.loc[10, "quality"] == "Good"
    assert table.loc[11, "quality"] == "Poor"
    assert table.loc[11, "reason"] == "no signal"
    assert "50 Hz" in table.loc[12, "reason"]
    assert "noisier" in table.loc[13, "reason"]
    assert table.loc[14, "quality"] == "Poor"
    assert table.loc[10, "rms"] == pytest.approx(5, rel=0.05)
    assert table.loc[10, "noise_level"] == pytest.approx(5, rel=0.05)
