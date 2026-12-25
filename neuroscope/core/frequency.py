"""
Frequency analysis: spectra, band power, dominant frequency, spectrogram.

The frequency step of a spectrum is the sampling rate divided by the window
length. A fixed window that suits one device hides everything of interest on
another, so windows here are chosen from the frequency step that is needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.integrate import trapezoid

from neuroscope.core.signal_processing import as_matrix, check_sampling_rate

# Common EEG bands. Their edges vary a little between authors, and their
# functional names come from scalp and field recordings in whole brains.
BANDS: dict[str, tuple[float, float]] = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 12.0),
    "Beta": (12.0, 30.0),
    "Gamma": (30.0, 45.0),
}

# Extra band for micro-electrode recordings, where spikes have their energy.
SPIKE_BAND = {"Spike band": (300.0, 3000.0)}

# A band needs a few cycles of its slowest rhythm to be measured.
MIN_CYCLES = 3


def bands_for(modality: str) -> dict[str, tuple[float, float]]:
    """Bands offered for a modality. MEA recordings add the spike band."""
    if modality == "eeg":
        return dict(BANDS)
    # Electrodes inside or under tissue pick up faster field activity.
    wide = {**BANDS, "Gamma": (30.0, 100.0)}
    return {**wide, **SPIKE_BAND} if modality == "mea" else wide


def band_note(modality: str) -> str:
    """What the band names mean for this kind of recording."""
    if modality == "eeg":
        return (
            "Band edges follow common EEG usage. Exact limits differ "
            "between studies."
        )
    return (
        "Band names are borrowed from EEG and only label frequency ranges "
        "here. In cultures and tissue they do not imply the brain states "
        "that the same names stand for in scalp EEG."
    )


def band_availability(
    sampling_rate_hz: float,
    duration_s: float,
    bands: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Say which bands this recording can measure, and why not."""
    rate = check_sampling_rate(sampling_rate_hz)
    rows = []
    for name, (low, high) in (bands or BANDS).items():
        reason = ""
        if high >= rate / 2:
            reason = (
                f"Needs a sampling rate above {2 * high:g} Hz"
            )
        elif duration_s < MIN_CYCLES / low:
            reason = f"Needs at least {MIN_CYCLES / low:g} s of signal"
        rows.append({
            "band": name, "low_hz": low, "high_hz": high,
            "available": not reason, "reason": reason,
        })
    return pd.DataFrame(rows)


def window_length(
    sample_count: int, sampling_rate_hz: float, resolution_hz: float
) -> int:
    """Samples per window for a frequency step of about ``resolution_hz``."""
    if resolution_hz <= 0:
        raise ValueError("The frequency resolution must be positive.")
    wanted = int(np.ceil(sampling_rate_hz / resolution_hz))
    return max(8, min(wanted, sample_count))


def power_spectral_density(
    signals: np.ndarray,
    sampling_rate_hz: float,
    resolution_hz: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Power spectral density by Welch's method, in units squared per Hz.

    Averages Hann-windowed segments that overlap by half. Returns the
    frequencies and a frequencies x channels array. The step is coarser than
    ``resolution_hz`` when the recording is too short for it.
    """
    data = as_matrix(signals)
    rate = check_sampling_rate(sampling_rate_hz)
    if len(data) < 8:
        raise ValueError("At least 8 samples are needed for a spectrum.")
    frequencies, power = sps.welch(
        data,
        fs=rate,
        nperseg=window_length(len(data), rate, resolution_hz),
        detrend="constant",
        axis=0,
    )
    return frequencies, power


def amplitude_spectrum(
    signals: np.ndarray, sampling_rate_hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Single-sided FFT amplitude in signal units, Hann-windowed.

    A sine wave of amplitude A shows a peak of about A, up to 15% lower when
    its frequency falls between two steps.
    """
    data = as_matrix(signals)
    rate = check_sampling_rate(sampling_rate_hz)
    if len(data) < 8:
        raise ValueError("At least 8 samples are needed for a spectrum.")
    window = sps.get_window("hann", len(data))[:, None]
    spectrum = np.fft.rfft((data - data.mean(axis=0)) * window, axis=0)
    amplitude = 2 * np.abs(spectrum) / window.sum()
    amplitude[0] /= 2
    if len(data) % 2 == 0:
        amplitude[-1] /= 2
    return np.fft.rfftfreq(len(data), 1 / rate), amplitude


def dominant_frequency(
    frequencies: np.ndarray,
    power: np.ndarray,
    low_hz: float | None = None,
    high_hz: float | None = None,
) -> np.ndarray:
    """
    Frequency of the highest spectral peak in a range, for each channel.

    Zero frequency is never considered. Channels without power give NaN.
    Noise also has a highest point, so check the spectrum before reading
    this as a rhythm.
    """
    power = power[:, None] if np.ndim(power) == 1 else power
    chosen = frequencies > 0
    if low_hz is not None:
        chosen &= frequencies >= low_hz
    if high_hz is not None:
        chosen &= frequencies <= high_hz
    if not chosen.any():
        return np.full(power.shape[1], np.nan)
    part = power[chosen]
    result = frequencies[chosen][np.argmax(part, axis=0)]
    return np.where(part.max(axis=0) > 0, result, np.nan)


def band_power(
    frequencies: np.ndarray,
    power: np.ndarray,
    channel_ids: list[int],
    bands: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """
    Integrate the spectrum over each band.

    ``power`` is in units squared. ``relative_power`` is the share of the
    total over all given bands. A band with fewer than 2 spectral points
    gives NaN.
    """
    power = power[:, None] if np.ndim(power) == 1 else power
    names = list(bands)
    values = np.full((len(names), power.shape[1]), np.nan)

    for row, name in enumerate(names):
        low, high = bands[name]
        inside = (frequencies >= low) & (frequencies <= high)
        if inside.sum() >= 2 and frequencies[-1] >= high:
            values[row] = trapezoid(
                power[inside], frequencies[inside], axis=0
            )

    total = np.nansum(values, axis=0)
    share = np.divide(
        values, total, out=np.full_like(values, np.nan), where=total > 0
    )
    return pd.DataFrame([
        {
            "channel": channel, "band": name,
            "power": values[row, column],
            "relative_power": share[row, column],
        }
        for column, channel in enumerate(channel_ids)
        for row, name in enumerate(names)
    ])


def frequency_summary(
    signals: np.ndarray,
    sampling_rate_hz: float,
    channel_ids: list[int],
    bands: dict[str, tuple[float, float]] | None = None,
    resolution_hz: float = 0.5,
    low_hz: float | None = None,
    high_hz: float | None = None,
) -> dict[str, object]:
    """Spectrum, band power and dominant frequency for every channel."""
    data = as_matrix(signals)
    duration = len(data) / check_sampling_rate(sampling_rate_hz)
    availability = band_availability(sampling_rate_hz, duration, bands)
    usable = {
        row.band: (row.low_hz, row.high_hz)
        for row in availability.itertuples() if row.available
    }
    frequencies, power = power_spectral_density(
        data, sampling_rate_hz, resolution_hz
    )
    return {
        "frequencies_hz": frequencies,
        "psd": power,
        "resolution_hz": float(frequencies[1]),
        "availability": availability,
        "bands": band_power(frequencies, power, channel_ids, usable),
        "dominant": pd.DataFrame({
            "channel": channel_ids,
            "dominant_frequency_hz": dominant_frequency(
                frequencies, power, low_hz, high_hz
            ),
        }),
    }


def spectrogram(
    signal: np.ndarray,
    sampling_rate_hz: float,
    window_s: float = 1.0,
    overlap: float = 0.75,
    max_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Power over time and frequency for one channel.

    Returns frequencies, window centres in seconds, and power (frequencies x
    times). A longer window gives finer frequency steps but blurs time.
    """
    data = as_matrix(signal)
    rate = check_sampling_rate(sampling_rate_hz)
    if data.shape[1] != 1:
        raise ValueError("A spectrogram shows one channel at a time.")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be from 0 to below 1.")
    length = int(round(window_s * rate))
    if length < 8:
        raise ValueError("The window is too short for this sampling rate.")
    if length > len(data):
        raise ValueError(
            f"The signal is shorter than the {window_s:g} s window."
        )
    frequencies, times, power = sps.spectrogram(
        data[:, 0],
        fs=rate,
        window="hann",
        nperseg=length,
        noverlap=min(int(length * overlap), length - 1),
        detrend="constant",
    )
    if max_hz is not None:
        shown = frequencies <= max_hz
        frequencies, power = frequencies[shown], power[shown]
    return frequencies, times, power
