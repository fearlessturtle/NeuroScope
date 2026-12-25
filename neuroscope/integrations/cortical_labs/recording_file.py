"""
Open a CL1 HDF5 recording as a :class:`Recording`, signal included.

Spikes and attributes are read by ``cl1_recording``, whose documentation
describes the file layout.
"""

from __future__ import annotations

import os
from typing import Any, BinaryIO

import h5py
import numpy as np
import pandas as pd

from neuroscope.core.recording import (
    MEA,
    RECORDED,
    SIMULATED,
    SYNTHETIC,
    UNKNOWN,
    Recording,
    empty_spikes,
)
from neuroscope.integrations.cortical_labs.cl1_recording import (
    MAX_WAVEFORMS,
    _frames_from_start,
    _positive_number,
    _read_attribute,
    _read_recording,
)
from neuroscope.integrations.cortical_labs.layout import (
    UV_PER_SAMPLE_UNIT,
    channel_table,
)

SOURCE_NAME = "CL1 HDF5 recording"


def _origin(version: Any) -> str:
    if version == "SDK":
        return SIMULATED
    if version == "SYNTHETIC":     # written by NeuroScope's own test tool
        return SYNTHETIC
    return RECORDED if version else UNKNOWN


def open_cl1_file(
    source: str | os.PathLike | BinaryIO,
    load_signal: bool = True,
    signal_start_s: float = 0.0,
    max_signal_s: float = 60.0,
    max_waveforms: int = MAX_WAVEFORMS,
) -> Recording:
    """
    Load spikes, stimulation times and up to ``max_signal_s`` of signal.

    The signal limit keeps memory use in check: a minute of 64 channels at
    25 kHz takes about 0.4 GB.
    """
    if isinstance(source, (str, os.PathLike)):
        name = os.path.basename(source)
        if not os.path.isfile(source):
            raise ValueError(f"Recording not found: {source}")
    else:
        name = getattr(source, "name", "recording")
        source.seek(0)

    try:
        file = h5py.File(source, "r")
    except OSError as error:
        raise ValueError(
            f"{name} could not be opened as an HDF5 file. It may be "
            "damaged, or still being recorded."
        ) from error

    with file:
        return _read(
            file, name, load_signal, signal_start_s, max_signal_s,
            max_waveforms,
        )


def _read(
    file: h5py.File,
    name: str,
    load_signal: bool,
    signal_start_s: float,
    max_signal_s: float,
    max_waveforms: int,
) -> Recording:
    attributes = {key: _read_attribute(file.attrs, key) for key in file.attrs}
    samples = file.get("samples")
    has_samples = isinstance(samples, h5py.Dataset) and samples.ndim == 2
    has_samples = has_samples and samples.size > 0

    # Without spikes a file is still useful if it holds the raw signal.
    table = file.get("spikes")
    if has_samples and (table is None or len(table) == 0):
        spikes, waveforms = empty_spikes(), []
        warnings = ["This recording holds no detected spikes."]
        rate = _positive_number(
            attributes, "frames_per_second", "sampling_frequency"
        )
        if rate is None:
            raise ValueError("The recording does not state its sampling rate.")
        frames = _positive_number(attributes, "duration_frames")
        file_format = attributes.get("file_format")
        metadata = {
            "sampling_rate_hz": rate,
            "channel_count": samples.shape[1],
            "duration_s": (frames or len(samples)) / rate,
            "file_format_version": (
                file_format.get("version")
                if isinstance(file_format, dict) else None
            ),
        }
    else:
        spikes, waveforms, metadata = _read_recording(
            file, name, max_waveforms
        )
        warnings = metadata["import_warnings"]
        rate = metadata["sampling_rate_hz"]

    signals = None
    first = 0
    if load_signal and has_samples:
        first = int(round(signal_start_s * rate))
        if not 0 <= first < len(samples):
            raise ValueError(
                f"The signal covers 0 to {len(samples) / rate:.1f} s."
            )
        last = min(len(samples), first + int(max_signal_s * rate))
        scale = attributes.get("uV_per_sample_unit")
        if not isinstance(scale, (int, float)) or scale <= 0:
            scale = UV_PER_SAMPLE_UNIT
            warnings.append(
                "The file does not state its voltage scale. The documented "
                f"{scale} uV per unit was used."
            )
        signals = samples[first:last].astype(np.float32) * np.float32(scale)
        if last - first < len(samples):
            warnings.append(
                f"Signal loaded from {first / rate:g} to {last / rate:g} s "
                f"of {len(samples) / rate:.1f} s. Spikes cover the whole "
                "recording."
            )

    channels = int(
        metadata["channel_count"]
        or (samples.shape[1] if has_samples else 64)
    )
    if not spikes.empty:
        channels = max(channels, int(spikes["channel"].max()) + 1)
    if signals is not None and signals.shape[1] != channels:
        channels = signals.shape[1]

    return Recording(
        name=name,
        source=SOURCE_NAME,
        origin=_origin(metadata.get("file_format_version")),
        modality=MEA,
        signals=signals,
        channel_ids=list(range(channels)),
        sampling_rate_hz=float(rate),
        signal_start_s=first / rate,
        units="uV",
        spikes=spikes,
        waveforms=waveforms,
        events=_stimulation(file, attributes, rate),
        stated_duration_s=metadata.get("duration_s"),
        device={
            "vendor": "Cortical Labs",
            "model": (
                "CL SDK simulator"
                if metadata.get("file_format_version") == "SDK" else "CL1"
            ),
            "hostname": attributes.get("hostname"),
        },
        channel_metadata=channel_table(channels),
        source_metadata=attributes,
        warnings=list(warnings),
    )


def _stimulation(
    file: h5py.File, attributes: dict[str, Any], rate: float
) -> pd.DataFrame | None:
    table = file.get("stims")
    if table is None or len(table) == 0:
        return None
    frames = _frames_from_start(
        table.fields("timestamp")[:].astype(np.int64),
        attributes,
        _positive_number(attributes, "duration_frames"),
        [],
    )
    return pd.DataFrame({
        "timestamp_s": frames / rate,
        "channel": table.fields("channel")[:].astype(int),
        "event": "stimulation",
    })
