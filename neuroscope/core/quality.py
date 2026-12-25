"""Signal quality for every channel, with the reason for each verdict."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuroscope.core.frequency import power_spectral_density
from neuroscope.core.signal_processing import (
    as_matrix,
    check_sampling_rate,
    detect_artifacts,
    robust_scale,
)

GOOD, CHECK, POOR = "Good", "Check", "Poor"

# Starting points for a first look, not validated limits.
DEFAULT_LIMITS = {
    "artifact_percent_check": 1.0,
    "artifact_percent_poor": 10.0,
    "mains_ratio_check": 10.0,
    "noise_factor_check": 3.0,
}


def noise_level(signals: np.ndarray) -> np.ndarray:
    """
    Sample-to-sample noise SD of each channel.

    Uses the MAD of first differences divided by sqrt(2). Slow activity
    cancels out, so this measures fast noise. It is too low if the signal
    was low-pass filtered.
    """
    steps = np.diff(as_matrix(signals), axis=0)
    return robust_scale(steps)[1] / np.sqrt(2)


def mains_ratio(
    signals: np.ndarray, sampling_rate_hz: float, mains_hz: float
) -> np.ndarray:
    """Power within 1 Hz of the mains frequency, relative to 3-8 Hz away."""
    data = as_matrix(signals)
    empty = np.full(data.shape[1], np.nan)
    if (
        mains_hz + 8 >= sampling_rate_hz / 2
        or len(data) < 2 * sampling_rate_hz
    ):
        return empty
    frequencies, power = power_spectral_density(data, sampling_rate_hz, 0.5)
    distance = np.abs(frequencies - mains_hz)
    near = power[distance <= 1].mean(axis=0)
    around = np.median(power[(distance >= 3) & (distance <= 8)], axis=0)
    return np.divide(near, around, out=empty, where=around > 0)


def quality_table(
    signals: np.ndarray,
    sampling_rate_hz: float,
    channel_ids: list[int],
    mains_hz: float = 50.0,
    keep_spikes: bool = True,
    spikes: pd.DataFrame | None = None,
    limits: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Quality measures and a verdict for every channel.

    ``signal_to_noise_db`` compares the RMS of the channel with its fast
    noise. ``spike_snr`` is the median spike amplitude divided by the noise
    SD of the spike band, and only exists where spikes were detected in this
    signal. Both describe the recording, not the health of the cells.
    """
    data = as_matrix(signals)
    rate = check_sampling_rate(sampling_rate_hz)
    limit = {**DEFAULT_LIMITS, **(limits or {})}

    centred = data - robust_scale(data)[0]
    rms = np.sqrt(np.mean(centred ** 2, axis=0))
    noise = noise_level(data)
    artifacts = detect_artifacts(
        data, rate, channel_ids, keep_spikes=keep_spikes
    )
    counts = artifacts.per_channel(channel_ids)
    mains = mains_ratio(data, rate, mains_hz)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_db = 20 * np.log10(rms / noise)

    table = pd.DataFrame({
        "channel": channel_ids,
        "rms": rms,
        "peak_to_peak": np.ptp(data, axis=0),
        "peak_amplitude": np.abs(centred).max(axis=0),
        "noise_level": noise,
        "signal_to_noise_db": np.where(np.isfinite(ratio_db), ratio_db, np.nan),
        "mains_ratio": mains,
        "artifact_count": counts["artifact_count"],
        "artifact_percent": counts["artifact_percent"],
    })

    if spikes is not None and "amplitude" in spikes.columns:
        size = spikes["amplitude"].abs().groupby(spikes["channel"]).median()
        band = spikes.attrs.get("noise_sd", {})
        table["spike_snr"] = [
            size.get(c, np.nan) / band[c] if band.get(c) else np.nan
            for c in channel_ids
        ]

    working = noise[np.ptp(data, axis=0) > 0]
    typical = float(np.median(working)) if len(working) >= 4 else np.nan
    verdicts, reasons = [], []

    for row in table.itertuples():
        found: list[str] = []
        verdict = GOOD
        if row.peak_to_peak == 0:
            verdict, found = POOR, ["no signal"]
        else:
            if row.artifact_percent >= limit["artifact_percent_poor"]:
                verdict = POOR
            elif row.artifact_percent >= limit["artifact_percent_check"]:
                verdict = CHECK
            if verdict != GOOD:
                found.append(f"{row.artifact_percent:.1f}% artifacts")
            if row.mains_ratio >= limit["mains_ratio_check"]:
                found.append(f"{mains_hz:g} Hz interference")
            if np.isfinite(typical) and typical > 0:
                if row.noise_level > limit["noise_factor_check"] * typical:
                    found.append("noisier than other channels")
                if row.noise_level * limit["noise_factor_check"] < typical:
                    found.append("quieter than other channels")
            if found and verdict == GOOD:
                verdict = CHECK
        verdicts.append(verdict)
        reasons.append(", ".join(found))

    table["quality"] = verdicts
    table["reason"] = reasons
    return table
