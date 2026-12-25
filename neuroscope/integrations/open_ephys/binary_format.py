"""
Read recordings in the Open Ephys Binary format.

Written from the published format description, so it needs no Open Ephys
package. https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Binary-format.html

    Record Node N/experimentN/recordingN/
        structure.oebin                    JSON description
        continuous/<stream>/continuous.dat int16, one value per channel in turn
        continuous/<stream>/sample_numbers.npy   (timestamps.npy before 0.6)
        continuous/<stream>/timestamps.npy       seconds, from 0.6
        events/<stream>/TTL*/...

A folder can hold many recordings and streams. They may have different
sampling rates, so one stream is opened at a time.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import OTHER, UNKNOWN, Recording

SOURCE_NAME = "Open Ephys Binary recording"


@dataclass(frozen=True)
class BinaryStream:
    """One continuous stream inside a recording folder."""

    folder: Path                # the folder with structure.oebin
    info: dict[str, Any]
    gui_version: str

    @property
    def name(self) -> str:
        return self.info.get("stream_name") or self.info["folder_name"]

    @property
    def label(self) -> str:
        parts = self.folder.parts[-3:]
        return (
            f"{' / '.join(parts)}: {self.name} "
            f"({self.info['num_channels']} channels, "
            f"{self.info['sample_rate']:g} Hz)"
        )

    @property
    def data_folder(self) -> Path:
        # The header is untrusted, so it must not lead out of the recording.
        base = (self.folder / "continuous").resolve()
        folder = (base / self.info["folder_name"].strip("/\\")).resolve()
        if not folder.is_relative_to(base):
            raise ValueError("The recording names a folder outside itself.")
        return folder


def _natural(path: Path) -> list[Any]:
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", str(path))
    ]


def list_streams(folder: str | os.PathLike) -> list[BinaryStream]:
    """Find every continuous stream in a session or recording folder."""
    root = Path(folder).expanduser()
    if root.is_file() and root.name == "structure.oebin":
        root = root.parent
    if not root.is_dir():
        raise ValueError(f"Folder not found: {folder}")
    headers = sorted(root.rglob("structure.oebin"), key=_natural)
    if not headers:
        raise ValueError(
            "No structure.oebin file was found, so this is not an Open Ephys "
            "Binary recording. NWB and the older .continuous format are not "
            "supported."
        )
    streams = []
    for header in headers:
        try:
            info = json.loads(header.read_text(encoding="utf-8"))
            version = str(info["GUI version"])
            for stream in info["continuous"]:
                for key in (
                    "folder_name", "sample_rate", "num_channels", "channels"
                ):
                    stream[key]
                streams.append(BinaryStream(header.parent, stream, version))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{header} is damaged or has an unknown layout ({error!r})."
            ) from error
    if not streams:
        raise ValueError("This recording has no continuous signal.")
    return streams


def _version(text: str) -> tuple[int, int]:
    numbers = re.findall(r"\d+", text)
    return int(numbers[0]), int(numbers[1]) if len(numbers) > 1 else 0


def _is_adc(channel: dict[str, Any]) -> bool:
    unit = str(channel.get("units", "")).strip().lower()
    if unit:
        return unit in ("v", "volts")
    return str(channel.get("channel_name", "")).upper().startswith("ADC")


def open_stream(
    stream: BinaryStream,
    start_s: float = 0.0,
    max_signal_s: float = 60.0,
    modality: str = OTHER,
    include_adc: bool = False,
) -> Recording:
    """
    Load part of one stream as a recording in microvolts.

    Analog inputs (ADC) are in volts and are not neural, so they are left out
    unless ``include_adc`` is set. They are then converted to microvolts too.
    """
    info = stream.info
    rate = float(info["sample_rate"])
    channels = info["channels"]
    count = int(info["num_channels"])
    folder = stream.data_folder
    warnings = []

    data_file = folder / "continuous.dat"
    if not data_file.is_file():
        raise ValueError(f"Missing file: {data_file}")
    if len(channels) != count or count < 1:
        raise ValueError("The header lists a different number of channels.")
    values = data_file.stat().st_size // 2
    if values < count:
        raise ValueError("The recording holds no samples.")
    total = values // count
    if values % count:
        warnings.append(
            "The data file ends in the middle of a sample, as after an "
            "interrupted recording. The incomplete sample was left out."
        )
    raw = np.memmap(data_file, dtype="<i2", mode="r", shape=(total, count))

    first = int(round(start_s * rate))
    if not 0 <= first < total:
        raise ValueError(f"The signal covers 0 to {total / rate:.1f} s.")
    last = min(total, first + max(1, int(max_signal_s * rate)))

    adc = [_is_adc(channel) for channel in channels]
    kept = [i for i in range(count) if include_adc or not adc[i]]
    if not kept:
        raise ValueError(
            "This stream holds only analog inputs (ADC). Choose to include "
            "them, or open another stream."
        )
    if len(kept) < count:
        warnings.append(
            f"{count - len(kept)} analog input channels were left out."
        )
    scale = np.array([
        float(channels[i]["bit_volts"]) * (1e6 if adc[i] else 1.0)
        for i in kept
    ], dtype=np.float32)
    signals = raw[first:last][:, kept].astype(np.float32) * scale
    if last - first < total:
        warnings.append(
            f"Signal loaded from {first / rate:g} to {last / rate:g} s of "
            f"{total / rate:.1f} s."
        )

    numbers, clock = _clock(folder, stream.gui_version, total)
    if numbers is None:
        warnings.append("The sample number file is missing or incomplete.")
    else:
        lost = int(numbers[-1]) - int(numbers[0]) + 1 - total
        if lost > 0:
            warnings.append(
                f"{lost:,} samples were lost during acquisition. Times after "
                "a loss are too early."
            )

    names = [str(channels[i].get("channel_name", f"CH{i}")) for i in kept]
    return Recording(
        name=f"{stream.folder.parts[-3]} {stream.name}"
        if len(stream.folder.parts) >= 3 else stream.name,
        source=SOURCE_NAME,
        origin=UNKNOWN,
        modality=modality,
        signals=signals,
        channel_ids=kept,
        sampling_rate_hz=rate,
        signal_start_s=first / rate,
        units="uV",
        events=_events(stream, rate, numbers),
        stated_duration_s=(last - first) / rate,
        start_s=first / rate,
        device={
            "vendor": "Open Ephys GUI",
            "gui_version": stream.gui_version,
            "source_processor": info.get("source_processor_name"),
        },
        channel_metadata=pd.DataFrame({
            "channel": kept,
            "name": names,
            "role": ["analog input" if adc[i] else "recording" for i in kept],
            "bit_volts": [float(channels[i]["bit_volts"]) for i in kept],
        }),
        source_metadata={
            "stream": info,
            "first_sample_number": (
                None if numbers is None else int(numbers[first])
            ),
            "first_timestamp_s": None if clock is None else float(clock[first]),
        },
        warnings=warnings,
    )


def _clock(
    folder: Path, version: str, total: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Sample numbers and seconds. Their file names changed in GUI 0.6."""

    def load(name: str) -> np.ndarray | None:
        try:
            values = np.load(folder / name, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError):
            return None
        return values if values.ndim == 1 and len(values) >= total else None

    if _version(version) >= (0, 6):
        numbers, clock = load("sample_numbers.npy"), load("timestamps.npy")
    else:
        numbers, clock = load("timestamps.npy"), None
    if numbers is not None:
        numbers = numbers[:total]
    return numbers, clock


def _events(
    stream: BinaryStream, rate: float, numbers: np.ndarray | None
) -> pd.DataFrame | None:
    """Digital input changes of this stream, on the stream's own clock."""
    if numbers is None:
        return None
    new = _version(stream.gui_version) >= (0, 6)
    # The part after the first dot names the stream. The part before it is
    # the plugin that made the event, which can differ.
    suffix = stream.info["folder_name"].strip("/\\").split(".", 1)[-1]
    rows = []
    for folder in sorted((stream.folder / "events").glob("*/TTL*")):
        if folder.parent.name.split(".", 1)[-1] != suffix:
            continue
        try:
            states = np.load(
                folder / ("states.npy" if new else "channel_states.npy"),
                allow_pickle=False,
            )
            samples = np.load(
                folder / ("sample_numbers.npy" if new else "timestamps.npy"),
                allow_pickle=False,
            )
        except (OSError, ValueError):
            continue
        rows += [
            {
                "timestamp_s": (int(sample) - int(numbers[0])) / rate,
                "event": f"TTL line {abs(int(state))} "
                         f"{'on' if state > 0 else 'off'}",
                "processor": folder.parent.name.split(".", 1)[0],
            }
            for state, sample in zip(states, samples)
        ]
    if not rows:
        return None
    return pd.DataFrame(rows).sort_values("timestamp_s", ignore_index=True)
