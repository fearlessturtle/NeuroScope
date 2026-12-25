"""
Read European Data Format (EDF and EDF+) files.

Written from the public specification (https://www.edfplus.info), so no extra
package is needed. EDF is common for EEG, and PhysioNet uses it.
"""

from __future__ import annotations

import os
from typing import BinaryIO

import numpy as np
import pandas as pd

from neuroscope.core.recording import EEG, UNKNOWN, Recording

ANNOTATIONS = "EDF Annotations"
TO_MICROVOLTS = {"uv": 1.0, "\u00b5v": 1.0, "mv": 1e3, "v": 1e6}


def open_edf(
    source: str | os.PathLike | BinaryIO,
    start_s: float = 0.0,
    max_signal_s: float = 60.0,
) -> Recording:
    """Load all voltage channels that share the most common sampling rate."""
    if isinstance(source, (str, os.PathLike)):
        if not os.path.isfile(source):
            raise ValueError(f"File not found: {source}")
        with open(source, "rb") as file:
            return _read(
                file, os.path.basename(source), start_s, max_signal_s
            )
    source.seek(0)
    return _read(
        source, getattr(source, "name", "recording.edf"), start_s,
        max_signal_s,
    )


def _read(
    file: BinaryIO, name: str, start_s: float, max_signal_s: float
) -> Recording:
    def text(size: int) -> str:
        return file.read(size).decode("latin-1").strip()

    try:
        if text(8) != "0":
            raise ValueError("not EDF")
        # Patient and recording fields can identify a person. They are
        # skipped, so they cannot end up in an export.
        file.read(160)
        text(16)
        header_size, reserved = int(text(8)), text(44)
        record_count, record_s = int(text(8)), float(text(8))
        count = int(text(4))
        if not 0 < count <= 4096:
            raise ValueError("bad channel count")
        labels = [text(16) for _ in range(count)]
        [text(80) for _ in range(count)]
        units = [text(8) for _ in range(count)]
        physical = np.array([
            [float(text(8)) for _ in range(count)] for _ in range(2)
        ])
        digital = np.array([
            [float(text(8)) for _ in range(count)] for _ in range(2)
        ])
        filters = [text(80) for _ in range(count)]
        sizes = np.array([int(text(8)) for _ in range(count)])
    except ValueError as error:
        raise ValueError(
            f"{name} is not a readable EDF file. BDF files are not supported."
        ) from error
    if record_s <= 0 or (sizes <= 0).any():
        raise ValueError("The EDF file has no regular signal.")
    if reserved.startswith("EDF+D"):
        raise ValueError(
            "This EDF+ file has gaps (EDF+D), which is not supported."
        )

    voltage = [
        i for i in range(count)
        if labels[i] != ANNOTATIONS and units[i].lower() in TO_MICROVOLTS
        and digital[1, i] != digital[0, i]
    ]
    if not voltage:
        raise ValueError("The EDF file has no voltage channels.")
    common = int(np.bincount(sizes[voltage]).argmax())
    used = [i for i in voltage if sizes[i] == common]
    warnings = []
    others = sum(label != ANNOTATIONS for label in labels) - len(used)
    if others:
        warnings.append(
            f"{others} channels with another unit or sampling rate were "
            "left out."
        )

    width = int(sizes.sum())
    file.seek(0, os.SEEK_END)
    available = (file.tell() - header_size) // (2 * width)
    if record_count > available:
        warnings.append("The file is shorter than its header says.")
    if record_count < 0 or record_count > available:
        record_count = available
    if record_count < 1:
        raise ValueError("The EDF file holds no data.")

    rate = common / record_s
    first = int(start_s / record_s)
    if not 0 <= first < record_count:
        raise ValueError(
            f"The signal covers 0 to {record_count * record_s:g} s."
        )
    last = min(
        record_count, first + max(1, int(np.ceil(max_signal_s / record_s)))
    )
    file.seek(header_size + first * width * 2)
    blocks = np.frombuffer(
        file.read((last - first) * width * 2), dtype="<i2"
    ).reshape(last - first, width)

    offsets = np.concatenate([[0], np.cumsum(sizes)])
    signals = np.empty(((last - first) * common, len(used)), np.float32)
    for column, i in enumerate(used):
        gain = (physical[1, i] - physical[0, i]) / (
            digital[1, i] - digital[0, i]
        )
        values = blocks[:, offsets[i]:offsets[i] + common].reshape(-1)
        signals[:, column] = (
            (values - digital[0, i]) * gain + physical[0, i]
        ) * TO_MICROVOLTS[units[i].lower()]
    if last - first < record_count:
        warnings.append(
            f"Signal loaded from {first * record_s:g} to "
            f"{last * record_s:g} s of {record_count * record_s:g} s."
        )
    begin = first * record_s
    return Recording(
        name=name,
        source="EDF file",
        origin=UNKNOWN,
        modality=EEG,
        signals=signals,
        channel_ids=list(range(len(used))),
        sampling_rate_hz=rate,
        signal_start_s=begin,
        start_s=begin,
        stated_duration_s=len(signals) / rate,
        units="uV",
        channel_metadata=pd.DataFrame({
            "channel": range(len(used)),
            "name": [labels[i].rstrip(".") for i in used],
            "role": "recording",
            "prefilter": [filters[i] for i in used],
        }),
        source_metadata={
            "format": reserved or "EDF", "record_duration_s": record_s,
        },
        warnings=warnings,
    )
