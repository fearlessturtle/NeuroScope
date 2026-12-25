"""A chain of processing steps, applied in a fixed and sensible order."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from neuroscope.core import signal_processing as sp
from neuroscope.core.pipeline import working_channels
from neuroscope.core.recording import EEG, Recording, interpolate_missing


@dataclass(frozen=True)
class CleaningSteps:
    """What to do. ``None`` or False leaves a step out."""

    fill_gaps_ms: float | None = None
    remove_artifacts: str | None = None    # "interpolate" or "median"
    artifact_threshold_sd: float = 6.0
    baseline: str | None = None            # "median", "mean" or "linear"
    reference: str | None = None           # "median" or "mean"
    notch_hz: float | None = None
    notch_harmonics: int = 1
    filter_kind: str | None = None         # one of FILTER_KINDS
    low_hz: float | None = None
    high_hz: float | None = None
    order: int = 4
    target_rate_hz: float | None = None
    normalize: str | None = None           # "zscore", "robust" or "minmax"

    @property
    def any(self) -> bool:
        return any((
            self.fill_gaps_ms, self.remove_artifacts, self.baseline,
            self.reference, self.notch_hz, self.filter_kind,
            self.target_rate_hz, self.normalize,
        ))


def clean(recording: Recording, steps: CleaningSteps) -> Recording:
    """
    Apply the chosen steps and note each one in the history.

    Artifacts go first, because a filter would smear them over their
    surroundings. The reference leaves out ground and reference electrodes.
    """
    if not recording.has_signals:
        raise ValueError("This recording has no signal.")
    if steps.fill_gaps_ms:
        recording = interpolate_missing(recording, steps.fill_gaps_ms / 1000)
    if recording.missing_samples and steps.any:
        raise ValueError(
            f"{recording.missing_samples:,} samples are missing. Fill short "
            "gaps, or select a time range without gaps."
        )
    rate = recording.sampling_rate_hz
    data = np.array(recording.signals, dtype=float)
    history: list[str] = []
    units = recording.units

    if steps.remove_artifacts:
        found = sp.detect_artifacts(
            data, rate, threshold_sd=steps.artifact_threshold_sd,
            keep_spikes=recording.modality != EEG,
        )
        data = sp.remove_artifacts(
            data, found.mask, steps.remove_artifacts,
            padding=int(rate * 0.001),
        )
        history.append(
            f"replaced {100 * found.mask.mean():.2f}% of samples marked as "
            f"artifacts beyond {steps.artifact_threshold_sd:g} SD "
            f"({steps.remove_artifacts})"
        )
    if steps.baseline:
        data = sp.correct_baseline(data, steps.baseline)
        history.append(f"baseline removed ({steps.baseline})")
    if steps.reference:
        used = [
            recording.channel_ids.index(c) for c in working_channels(recording)
        ]
        if len(used) < 3:
            raise ValueError("A common reference needs at least 3 channels.")
        data[:, used] = sp.common_reference(data[:, used], steps.reference)
        history.append(
            f"common {steps.reference} reference over {len(used)} channels"
        )
    if steps.notch_hz:
        data = sp.notch_filter(
            data, rate, steps.notch_hz, harmonics=steps.notch_harmonics
        )
        history.append(
            f"notch filter at {steps.notch_hz:g} Hz"
            + (f" and {steps.notch_harmonics - 1} harmonics"
               if steps.notch_harmonics > 1 else "")
        )
    if steps.filter_kind:
        data = sp.filter_signals(
            data, rate, steps.filter_kind, steps.low_hz, steps.high_hz,
            steps.order,
        )
        edges = {
            "lowpass": f"below {steps.high_hz:g} Hz" if steps.high_hz else "",
            "highpass": f"above {steps.low_hz:g} Hz" if steps.low_hz else "",
        }.get(steps.filter_kind) or f"{steps.low_hz:g} to {steps.high_hz:g} Hz"
        history.append(
            f"{steps.filter_kind} filter {edges}, order {steps.order}, "
            "zero phase"
        )
    stamps = recording.timestamps_s
    if steps.target_rate_hz and steps.target_rate_hz < rate:
        before = len(data)
        data, rate = sp.downsample(data, rate, steps.target_rate_hz)
        if stamps is not None:
            stamps = stamps[::max(1, round(before / len(data)))][:len(data)]
        history.append(f"downsampled to {rate:g} Hz")
    if steps.normalize:
        data = sp.normalize(data, steps.normalize)
        units = "no unit (normalized)"
        history.append(f"normalized ({steps.normalize})")

    return replace(
        recording,
        signals=data.astype(np.float32),
        sampling_rate_hz=rate,
        timestamps_s=stamps,
        units=units,
        warnings=list(recording.warnings),
        history=recording.history + history,
    )
