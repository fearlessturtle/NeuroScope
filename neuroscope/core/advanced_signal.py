"""
Signal analysis for one channel at a time, from NeuroScope 4.0.

New code should prefer ``signal_processing``, ``frequency`` and ``quality``,
which handle all channels at once.
"""

import numpy as np
import pandas as pd

from scipy.signal import (
    butter,
    sosfiltfilt,
    welch
)

from neuroscope.core import signal_processing


def validate_signal(signal):

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1:
        raise ValueError("Signal must be a one-dimensional array.")

    if len(signal) < 8:
        raise ValueError("Signal must contain at least 8 samples.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values.")

    return signal


def baseline_correction(signal):

    signal = validate_signal(signal)

    baseline = np.median(signal)

    corrected = signal - baseline

    return corrected


def bandpass_filter(
    signal,
    sampling_rate_hz,
    low_hz=1.0,
    high_hz=3000.0,
    order=4
):

    signal = validate_signal(signal)

    if sampling_rate_hz <= 0:
        raise ValueError("Sampling rate must be positive.")

    nyquist = sampling_rate_hz / 2.0

    if low_hz <= 0 or high_hz <= low_hz:
        raise ValueError("Invalid filter frequency range.")

    if high_hz >= nyquist:
        raise ValueError(
            "High cutoff must be lower than Nyquist frequency."
        )

    if len(signal) < 20:
        raise ValueError(
            "Signal is too short for reliable filtering."
        )

    sos = butter(
        order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sampling_rate_hz,
        output="sos"
    )

    filtered = sosfiltfilt(sos, signal)

    return filtered


def preprocess_signal(
    signal,
    sampling_rate_hz,
    low_hz=1.0,
    high_hz=3000.0,
    apply_filter=True
):

    signal = validate_signal(signal)

    corrected = baseline_correction(signal)

    if apply_filter:

        processed = bandpass_filter(
            corrected,
            sampling_rate_hz,
            low_hz,
            high_hz
        )

    else:

        processed = corrected

    return {
        "original": signal,
        "baseline_corrected": corrected,
        "processed": processed
    }


def detect_artifacts(signal, threshold_mad=6.0, sampling_rate_hz=None):
    """
    Mark samples far from the median.

    Without a sampling rate, spikes are marked too. With one, events as
    narrow as a spike are left alone (see signal_processing).
    """

    signal = validate_signal(signal)

    if threshold_mad <= 0:
        raise ValueError("threshold_mad must be positive.")

    median = np.median(signal)

    mad = np.median(
        np.abs(signal - median)
    )

    if sampling_rate_hz is not None:

        artifact_mask = signal_processing.detect_artifacts(
            signal, sampling_rate_hz, threshold_sd=threshold_mad
        ).mask[:, 0]

    elif mad == 0:

        artifact_mask = np.zeros(
            len(signal),
            dtype=bool
        )

    else:

        robust_sigma = 1.4826 * mad

        artifact_mask = (
            np.abs(signal - median)
            > threshold_mad * robust_sigma
        )

    return {
        "artifact_mask": artifact_mask,
        "artifact_indices": np.where(artifact_mask)[0],
        "artifact_count": int(np.sum(artifact_mask)),
        "artifact_percentage": float(
            np.mean(artifact_mask) * 100
        )
    }


def spectral_analysis(
    signal,
    sampling_rate_hz,
    nperseg=None
):

    signal = validate_signal(signal)

    if sampling_rate_hz <= 0:
        raise ValueError("Sampling rate must be positive.")

    if len(signal) < 8:
        raise ValueError("Not enough samples.")

    if nperseg is None:
        nperseg = max(256, int(np.ceil(sampling_rate_hz)))

    nperseg = min(nperseg, len(signal))

    frequencies, power = welch(
        signal,
        fs=sampling_rate_hz,
        nperseg=nperseg
    )

    power_sum = float(np.sum(power))

    # Power is the area under the density, so it does not depend on the step.
    total_power = float(np.trapezoid(power, frequencies))

    if len(power) > 1:

        dominant_index = int(
            np.argmax(power[1:]) + 1
        )

    else:

        dominant_index = 0

    dominant_frequency = float(
        frequencies[dominant_index]
    )

    if power_sum > 0:

        spectral_centroid = float(
            np.sum(frequencies * power)
            / power_sum
        )

    else:

        spectral_centroid = 0.0

    return {
        "frequencies_hz": frequencies,
        "power_spectral_density": power,
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": spectral_centroid,
        "total_spectral_power": total_power
    }


def signal_quality_metrics(signal):

    signal = validate_signal(signal)

    rms = float(
        np.sqrt(np.mean(signal ** 2))
    )

    peak_to_peak = float(
        np.max(signal) - np.min(signal)
    )

    peak_amplitude = float(
        np.max(np.abs(signal))
    )

    differences = np.diff(signal)

    if len(differences) > 0:

        noise_estimate = float(
            np.median(
                np.abs(differences - np.median(differences))
            ) / 0.6745 / np.sqrt(2)
        )

    else:

        noise_estimate = 0.0

    if noise_estimate > 0:

        snr_db = float(
            20 * np.log10(
                max(rms, 1e-12) / noise_estimate
            )
        )

    else:

        snr_db = None

    return {
        "rms": rms,
        "peak_to_peak": peak_to_peak,
        "peak_amplitude": peak_amplitude,
        "noise_estimate": noise_estimate,
        "snr_db_estimate": snr_db
    }


def analyze_waveforms(
    waveforms,
    sampling_rate_hz,
    apply_filter=False,
    low_hz=1.0,
    high_hz=3000.0
):

    results = []

    if isinstance(waveforms, pd.DataFrame):

        waveforms = waveforms.to_dict("records")

    for index, waveform in enumerate(waveforms):

        if isinstance(waveform, dict):

            samples = waveform.get(
                "samples",
                waveform.get("waveform", [])
            )

            channel = waveform.get(
                "channel",
                waveform.get("channel_id", -1)
            )

            timestamp = waveform.get(
                "timestamp_s",
                np.nan
            )

        else:

            samples = waveform
            channel = -1
            timestamp = np.nan

        try:

            signal = validate_signal(samples)

            processed = preprocess_signal(
                signal,
                sampling_rate_hz,
                low_hz=low_hz,
                high_hz=high_hz,
                apply_filter=apply_filter
            )

            clean_signal = processed["processed"]

            quality = signal_quality_metrics(
                clean_signal
            )

            artifacts = detect_artifacts(
                clean_signal
            )

            spectrum = spectral_analysis(
                clean_signal,
                sampling_rate_hz
            )

            results.append({

                "waveform_id": index,

                "channel": channel,

                "timestamp_s": timestamp,

                "rms": quality["rms"],

                "peak_to_peak": quality["peak_to_peak"],

                "snr_db_estimate": quality["snr_db_estimate"],

                "dominant_frequency_hz":
                    spectrum["dominant_frequency_hz"],

                "spectral_centroid_hz":
                    spectrum["spectral_centroid_hz"],

                "artifact_count":
                    artifacts["artifact_count"],

                "artifact_percentage":
                    artifacts["artifact_percentage"]

            })

        except Exception as error:

            results.append({

                "waveform_id": index,

                "channel": channel,

                "timestamp_s": timestamp,

                "error": str(error)

            })

    return pd.DataFrame(results)
