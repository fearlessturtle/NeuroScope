"""One place that opens any supported file and lists every data source."""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

from neuroscope.core.recording import OTHER, Recording
from neuroscope.integrations.base import READY, SourceStatus

FILE_TYPES = ["csv", "tsv", "h5", "hdf5", "npy", "npz", "edf", "zip"]

MAX_UNPACKED_BYTES = 4 * 1024 ** 3


def source_statuses(open_ephys_host: str = "localhost") -> dict[
    str, SourceStatus
]:
    """Availability of every source. Never raises for missing hardware."""
    from neuroscope.integrations.cortical_labs import cl_adapter
    from neuroscope.integrations.mentalab import explore_live
    from neuroscope.integrations.open_ephys import live

    return {
        "Cortical Labs": cl_adapter.status(),
        "Open Ephys": live.status(open_ephys_host),
        "Explorepy": explore_live.status(),
        "Offline files": SourceStatus(
            READY, "CSV, TSV, NumPy, EDF, CL1 HDF5 and Open Ephys Binary."
        ),
        "Synthetic": SourceStatus(READY, "Generated on this computer."),
    }


def open_file(
    source: str | os.PathLike | BinaryIO,
    *,
    time_unit: str = "seconds",
    sampling_rate_hz: float | None = None,
    content: str = "auto",
    units: str = "unknown",
    modality: str = OTHER,
    signal_start_s: float = 0.0,
    max_signal_s: float = 60.0,
    stream_index: int = 0,
) -> Recording:
    """
    Open a recording from any supported file or Open Ephys folder.

    The file name decides which reader is used. Options that a format does
    not need are ignored, because the file states them itself.
    """
    if isinstance(source, (str, os.PathLike)):
        source = Path(source).expanduser()
        if not source.exists():
            raise ValueError(f"There is no file or folder at {source}.")
        if source.is_dir() or source.name == "structure.oebin":
            return _open_ephys(
                source, stream_index, signal_start_s, max_signal_s, modality
            )
        name = source.name
    else:
        name = getattr(source, "name", "")
    lower = name.lower()

    if lower.endswith((".h5", ".hdf5")):
        from neuroscope.integrations.cortical_labs.recording_file import (
            open_cl1_file,
        )
        return open_cl1_file(
            source, signal_start_s=signal_start_s, max_signal_s=max_signal_s
        )
    if lower.endswith((".npy", ".npz")):
        from neuroscope.integrations.offline import open_numpy
        return open_numpy(source, sampling_rate_hz, units, modality)
    if lower.endswith(".edf"):
        from neuroscope.integrations.edf import open_edf
        return open_edf(source, signal_start_s, max_signal_s)
    if lower.endswith("_exg.csv"):
        from neuroscope.integrations.mentalab.csv_files import (
            open_explore_csv,
        )
        return open_explore_csv(source)
    if lower.endswith((".csv", ".tsv")):
        from neuroscope.integrations.offline import open_table
        return open_table(
            source, time_unit, sampling_rate_hz, content, units, modality
        )
    if lower.endswith(".zip"):
        with tempfile.TemporaryDirectory() as folder:
            unpack(source, folder)
            return _open_ephys(
                folder, stream_index, signal_start_s, max_signal_s, modality
            )
    raise ValueError(
        "Unsupported file type. Supported: " + ", ".join(FILE_TYPES)
        + ", or an Open Ephys folder."
    )


def unpack(source: str | os.PathLike | BinaryIO, folder: str) -> None:
    """Unpack a zip into ``folder``, and refuse suspicious ones."""
    root = Path(folder).resolve()
    try:
        with zipfile.ZipFile(source) as archive:
            if sum(i.file_size for i in archive.infolist()) > (
                MAX_UNPACKED_BYTES
            ):
                raise ValueError(
                    "The zip file is too large to unpack. Enter the path of "
                    "the unpacked folder instead."
                )
            for item in archive.infolist():
                if not (root / item.filename).resolve().is_relative_to(root):
                    raise ValueError("The zip file has unsafe paths.")
            archive.extractall(root)
    except zipfile.BadZipFile as error:
        raise ValueError("The zip file is damaged.") from error


def list_file_streams(source: str | os.PathLike) -> list[str]:
    """Names of the streams in an Open Ephys folder."""
    from neuroscope.integrations.open_ephys.binary_format import list_streams
    return [stream.label for stream in list_streams(source)]


def _open_ephys(
    folder: Any, index: int, start_s: float, max_signal_s: float,
    modality: str,
) -> Recording:
    from neuroscope.integrations.open_ephys.binary_format import (
        list_streams,
        open_stream,
    )
    streams = list_streams(folder)
    if not 0 <= index < len(streams):
        raise ValueError(f"Choose a stream from 0 to {len(streams) - 1}.")
    recording = open_stream(streams[index], start_s, max_signal_s, modality)
    if len(streams) > 1:
        recording.warnings.append(
            f"This is stream {index + 1} of {len(streams)}. The others were "
            "not loaded."
        )
    return recording
