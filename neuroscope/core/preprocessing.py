
import numpy as np
import pandas as pd


def preprocess_spikes(spikes, channel_count=None):
    """
    Validate and clean spike event data.

    Required columns:
        timestamp_s
        channel

    Returns:
        cleaned_spikes, report
    """

    required = {"timestamp_s", "channel"}

    if not required.issubset(spikes.columns):
        raise ValueError(
            "Spike data must contain timestamp_s and channel."
        )

    original_count = len(spikes)

    df = spikes.copy()

    df["timestamp_s"] = pd.to_numeric(
        df["timestamp_s"], errors="coerce"
    )

    df["channel"] = pd.to_numeric(
        df["channel"], errors="coerce"
    )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["timestamp_s", "channel"])

    df = df[
        (df["timestamp_s"] >= 0) &
        (df["channel"] >= 0)
    ]

    if channel_count is not None:
        df = df[df["channel"] < channel_count]

    df["channel"] = df["channel"].astype(int)

    cleaned = (
        df.sort_values(["timestamp_s", "channel"])
        .reset_index(drop=True)
    )

    report = {
        "original_events": int(original_count),
        "cleaned_events": int(len(cleaned)),
        "removed_events": int(original_count - len(cleaned)),
        "active_channels": int(cleaned["channel"].nunique()),
        "duplicate_events": int(
            cleaned.duplicated(
                subset=["timestamp_s", "channel"]
            ).sum()
        ),
        "time_min_s": (
            float(cleaned["timestamp_s"].min())
            if not cleaned.empty else None
        ),
        "time_max_s": (
            float(cleaned["timestamp_s"].max())
            if not cleaned.empty else None
        )
    }

    return cleaned, report


def preprocess_waveforms(
    waveforms,
    baseline_correction=False,
    baseline_samples=20
):
    """
    Validate waveform records and optionally apply
    baseline correction.

    Baseline correction subtracts the median of the
    initial samples from the entire waveform.

    Returns:
        processed_waveforms, report
    """

    processed = []
    invalid_count = 0

    for record in waveforms:

        if "samples" not in record:
            invalid_count += 1
            continue

        samples = np.asarray(
            record["samples"],
            dtype=np.float32
        )

        if samples.ndim != 1 or len(samples) == 0:
            invalid_count += 1
            continue

        if not np.all(np.isfinite(samples)):
            invalid_count += 1
            continue

        samples = samples.copy()

        if baseline_correction:
            if baseline_samples <= 0:
                raise ValueError(
                    "baseline_samples must be positive."
                )

            count = min(baseline_samples, len(samples))

            baseline = np.median(samples[:count])
            samples = samples - baseline

        new_record = dict(record)
        new_record["samples"] = samples

        processed.append(new_record)

    report = {
        "original_waveforms": int(len(waveforms)),
        "processed_waveforms": int(len(processed)),
        "invalid_waveforms": int(invalid_count),
        "baseline_correction": bool(baseline_correction),
        "baseline_samples": (
            int(baseline_samples)
            if baseline_correction else None
        )
    }

    return processed, report


def validate_metadata(metadata):
    """
    Check basic recording metadata.
    """

    required = [
        "sampling_rate_hz",
        "channel_count"
    ]

    missing = [
        key for key in required
        if key not in metadata
    ]

    if missing:
        raise ValueError(
            f"Missing metadata fields: {missing}"
        )

    sampling_rate = metadata["sampling_rate_hz"]
    channel_count = metadata["channel_count"]

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    if channel_count <= 0:
        raise ValueError("Channel count must be positive.")

    return {
        "valid": True,
        "sampling_rate_hz": int(sampling_rate),
        "channel_count": int(channel_count)
    }
