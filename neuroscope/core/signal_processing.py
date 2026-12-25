"""
Filtering, referencing, baseline correction, normalization and artifacts.

Every function takes ``signals`` as samples x channels (or one channel as a
1-D array) and returns the same shape, so all channels are processed at once.
docs/METHODS.md describes the assumptions and limits of each method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import (
    butter,
    detrend,
    filtfilt,
    iirnotch,
    resample_poly,
    sosfiltfilt,
)

FILTER_KINDS = ("lowpass", "highpass", "bandpass")

# Scales a median absolute deviation to the SD of a normal distribution.
MAD_TO_SD = 1.4826


# Enough samples for a stable median. More only costs time.
_ROBUST_SAMPLES = 100_000


def robust_scale(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Median and MAD-based SD of every channel.

    Long signals are estimated from evenly spaced samples.
    """
    step = max(1, len(data) // _ROBUST_SAMPLES)
    # One channel after the other in memory makes the median much faster.
    part = np.ascontiguousarray(data[::step].T)
    centre = np.median(part, axis=1)
    spread = np.median(np.abs(part - centre[:, None]), axis=1)
    return centre, MAD_TO_SD * spread


def as_matrix(signals: np.ndarray) -> np.ndarray:
    """Return a float samples x channels array, or explain what is wrong."""
    data = np.asarray(signals, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.size == 0:
        raise ValueError("Signals must be a non-empty samples x channels array.")
    if not np.isfinite(data).all():
        raise ValueError(
            "The signal has missing or infinite samples. Fill short gaps "
            "first, or choose channels and times without gaps."
        )
    return data


def check_sampling_rate(sampling_rate_hz: float) -> float:
    rate = float(sampling_rate_hz)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Sampling rate must be a positive number.")
    return rate


def _shaped(result: np.ndarray, original: np.ndarray) -> np.ndarray:
    return result[:, 0] if np.ndim(original) == 1 else result


def filter_signals(
    signals: np.ndarray,
    sampling_rate_hz: float,
    kind: str = "bandpass",
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    """
    Zero-phase Butterworth filter.

    ``low_hz`` is the lower edge of the band that is kept (highpass and
    bandpass). ``high_hz`` is the upper edge (lowpass and bandpass). The
    filter runs forwards and backwards, so it adds no delay but the
    attenuation at each edge is 6 dB instead of 3 dB.
    """
    data = as_matrix(signals)
    rate = check_sampling_rate(sampling_rate_hz)

    if kind not in FILTER_KINDS:
        raise ValueError(f"Unknown filter type: {kind}")

    edges = {
        "lowpass": [high_hz],
        "highpass": [low_hz],
        "bandpass": [low_hz, high_hz],
    }[kind]

    if any(edge is None for edge in edges):
        raise ValueError(f"A {kind} filter needs its cutoff frequency.")
    if any(not 0 < edge < rate / 2 for edge in edges):
        raise ValueError(
            f"Cutoff frequencies must be above 0 and below {rate / 2:g} Hz, "
            "half the sampling rate."
        )
    if kind == "bandpass" and low_hz >= high_hz:
        raise ValueError("The low cutoff must be below the high cutoff.")

    sos = butter(
        order,
        edges if kind == "bandpass" else edges[0],
        btype=kind,
        fs=rate,
        output="sos",
    )
    padding = 3 * (2 * len(sos) + 1)
    if len(data) <= padding:
        raise ValueError(
            f"The signal is too short to filter: {len(data)} samples, "
            f"more than {padding} are needed."
        )
    return _shaped(sosfiltfilt(sos, data, axis=0), signals)


def notch_filter(
    signals: np.ndarray,
    sampling_rate_hz: float,
    frequency_hz: float = 50.0,
    quality: float = 30.0,
    harmonics: int = 1,
) -> np.ndarray:
    """
    Remove mains interference at ``frequency_hz`` and its harmonics.

    ``harmonics`` counts the frequencies removed, starting with the mains
    frequency itself. Those above half the sampling rate are skipped.
    """
    data = as_matrix(signals)
    rate = check_sampling_rate(sampling_rate_hz)
    if not 0 < frequency_hz < rate / 2:
        raise ValueError(
            f"The notch frequency must be below {rate / 2:g} Hz."
        )
    if quality <= 0 or harmonics < 1:
        raise ValueError("Quality and harmonics must be positive.")
    if len(data) <= 9:
        raise ValueError("The signal is too short to filter.")

    for multiple in range(1, harmonics + 1):
        target = frequency_hz * multiple
        if target >= rate / 2:
            break
        b, a = iirnotch(target, quality, fs=rate)
        data = filtfilt(b, a, data, axis=0)
    return _shaped(data, signals)


def common_reference(signals: np.ndarray, method: str = "median") -> np.ndarray:
    """
    Reduce noise shared by all channels by subtracting it.

    Also removes real activity that is common to all channels, and creates
    small negative correlations between them. Do not use it before measuring
    network-wide synchrony.
    """
    data = as_matrix(signals)
    if data.shape[1] < 3:
        raise ValueError("Common referencing needs at least 3 channels.")
    if method == "median":
        shared = np.median(data, axis=1, keepdims=True)
    elif method == "mean":
        shared = data.mean(axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown reference method: {method}")
    return data - shared


def correct_baseline(signals: np.ndarray, method: str = "median") -> np.ndarray:
    """Subtract each channel's median, mean, or best-fitting line."""
    data = as_matrix(signals)
    if method == "median":
        result = data - np.median(data, axis=0)
    elif method == "mean":
        result = data - data.mean(axis=0)
    elif method == "linear":
        result = detrend(data, axis=0, type="linear")
    else:
        raise ValueError(f"Unknown baseline method: {method}")
    return _shaped(result, signals)


def normalize(signals: np.ndarray, method: str = "zscore") -> np.ndarray:
    """
    Put channels on a common scale. The result has no physical unit.

    zscore: mean 0 and SD 1. robust: median 0 and scaled MAD 1, less
    affected by spikes. minmax: 0 to 1. Constant channels become 0.
    """
    data = as_matrix(signals)
    if method == "zscore":
        centre, scale = data.mean(axis=0), data.std(axis=0)
    elif method == "robust":
        centre = np.median(data, axis=0)
        scale = MAD_TO_SD * np.median(np.abs(data - centre), axis=0)
    elif method == "minmax":
        centre, scale = data.min(axis=0), np.ptp(data, axis=0)
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    # Rounding leaves a tiny spread on a constant channel.
    flat = scale <= 1e-12 * np.maximum(1.0, np.abs(centre))
    result = (data - centre) / np.where(flat, 1.0, scale)
    result[:, flat] = 0.0
    return _shaped(result, signals)


def downsample(
    signals: np.ndarray, sampling_rate_hz: float, target_hz: float
) -> tuple[np.ndarray, float]:
    """
    Lower the sampling rate by a whole factor, with an anti-alias filter.

    Returns the signals and the rate reached, which is at least
    ``target_hz``.
    """
    rate = check_sampling_rate(sampling_rate_hz)
    factor = int(rate // check_sampling_rate(target_hz))
    if factor <= 1:
        return np.asarray(signals, dtype=float), rate
    data = as_matrix(signals)
    return (
        _shaped(resample_poly(data, 1, factor, axis=0, padtype="line"), signals),
        rate / factor,
    )


@dataclass
class Artifacts:
    """``mask`` marks bad samples. ``table`` has one row per artifact."""

    mask: np.ndarray
    table: pd.DataFrame

    def per_channel(self, channel_ids: list[int]) -> pd.DataFrame:
        counts = self.table.groupby("channel").size()
        return pd.DataFrame({
            "channel": channel_ids,
            "artifact_count": [int(counts.get(c, 0)) for c in channel_ids],
            "artifact_percent": self.mask.mean(axis=0) * 100,
        })


ARTIFACT_COLUMNS = [
    "channel", "start_s", "duration_ms", "peak", "reason"
]


def _runs(mask: np.ndarray, merge: int = 0) -> list[tuple[int, int]]:
    """Start and stop of each True run, joining runs up to ``merge`` apart."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    runs: list[tuple[int, int]] = []
    for start, stop in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    ):
        if runs and start - runs[-1][1] <= merge:
            runs[-1] = (runs[-1][0], int(stop))
        else:
            runs.append((int(start), int(stop)))
    return runs


def _half_width(values: np.ndarray, peak: int, limit: int) -> int:
    """Samples around ``peak`` that stay above half its height."""
    signed = values * np.sign(values[peak])
    half = signed[peak] / 2
    left = right = peak
    while left > 0 and peak - left < limit and signed[left - 1] > half:
        left -= 1
    while (
        right < len(values) - 1
        and right - peak < limit
        and signed[right + 1] > half
    ):
        right += 1
    return right - left + 1


def detect_artifacts(
    signals: np.ndarray,
    sampling_rate_hz: float,
    channel_ids: list[int] | None = None,
    threshold_sd: float = 6.0,
    keep_spikes: bool = True,
    flat_ms: float = 20.0,
    start_s: float = 0.0,
) -> Artifacts:
    """
    Find samples that are unlikely to be neural.

    A stretch is marked when it goes beyond ``threshold_sd`` robust standard
    deviations from the channel's median, or stays exactly constant for
    ``flat_ms``.

    With ``keep_spikes``, an event is left alone when its width at half
    height is 0.1 to 1.5 ms, as for an extracellular spike. That needs a
    sampling rate of at least 20 kHz to be told apart reliably, so below
    that every large event is marked.
    """
    data = as_matrix(signals)
    rate = check_sampling_rate(sampling_rate_hz)
    if threshold_sd <= 0:
        raise ValueError("The threshold must be positive.")
    ids = list(range(data.shape[1])) if channel_ids is None else channel_ids

    centre, spread = robust_scale(data)
    mask = np.zeros(data.shape, dtype=bool)
    rows = []

    spike_test = keep_spikes and rate >= 20_000
    merge = int(rate * 0.0005)
    shortest, longest = 0.0001 * rate, 0.0015 * rate
    flat_length = max(3, int(round(rate * flat_ms / 1000)))

    for column, channel in enumerate(ids):
        values = data[:, column] - centre[column]
        found: list[tuple[int, int, str]] = []

        if spread[column] > 0:
            large = np.abs(values) > threshold_sd * spread[column]
            for start, stop in _runs(large, merge):
                peak = start + int(np.argmax(np.abs(values[start:stop])))
                width = _half_width(values, peak, int(2 * longest) + 1)
                if spike_test and shortest <= width <= longest:
                    continue
                found.append((start, stop, "amplitude"))

        for start, stop in _runs(np.diff(data[:, column]) == 0):
            if stop - start + 1 >= flat_length:
                found.append((start, stop + 1, "flat"))

        for start, stop, reason in found:
            mask[start:stop, column] = True
            rows.append({
                "channel": channel,
                "start_s": start_s + start / rate,
                "duration_ms": (stop - start) / rate * 1000,
                "peak": float(
                    data[start:stop, column][
                        np.argmax(np.abs(values[start:stop]))
                    ]
                ),
                "reason": reason,
            })

    table = pd.DataFrame(rows, columns=ARTIFACT_COLUMNS)
    table = table.sort_values(["start_s", "channel"], ignore_index=True)
    return Artifacts(mask, table)


def remove_artifacts(
    signals: np.ndarray,
    mask: np.ndarray,
    method: str = "interpolate",
    padding: int = 0,
) -> np.ndarray:
    """
    Replace marked samples by a straight line (interpolate) or by the
    channel's median (blank). ``padding`` widens each marked stretch.

    The replaced stretches hold no information. A channel that is marked
    everywhere is refused, because nothing would be left to work from.
    """
    data = as_matrix(signals).copy()
    bad = np.asarray(mask, dtype=bool)
    bad = (bad[:, None] if bad.ndim == 1 else bad).copy()
    if bad.shape != data.shape:
        raise ValueError("The artifact mask must match the signals.")
    if method not in ("interpolate", "blank"):
        raise ValueError(f"Unknown removal method: {method}")

    index = np.arange(len(data))
    for column in range(data.shape[1]):
        if not bad[:, column].any():
            continue
        if padding:
            for start, stop in _runs(bad[:, column]):
                bad[max(0, start - padding):stop + padding, column] = True
        good = ~bad[:, column]
        if not good.any():
            raise ValueError(
                "A channel is marked as artifact throughout. Leave it out."
            )
        if method == "interpolate":
            data[bad[:, column], column] = np.interp(
                index[bad[:, column]], index[good], data[good, column]
            )
        else:
            data[bad[:, column], column] = np.median(data[good, column])
    return _shaped(data, signals)
