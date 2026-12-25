"""
Import CL1 HDF5 recordings (made with ``neurons.record()``).

File layout, taken from cl-sdk 1.0.1 and docs.corticallabs.com:

    /                 attributes: frames_per_second, start_timestamp,
                      duration_frames, channel_count, file_format, ...
    /spikes           table: timestamp (frames), channel, samples (75 x µV)
    /stims            table: timestamp (frames), channel
    /samples          int16 raw signal, frames x channels
    /data_stream      application data streams

Each group or table is absent when it was excluded from the recording.
Only spikes are imported. The raw signal is never read, so long
recordings open quickly.
"""

import io
import os
import pickle

import h5py
import numpy as np
import pandas as pd


CL1_EXTENSIONS = (".h5", ".hdf5")

# Waveforms are kept in memory one record at a time, so very long
# recordings are capped. Spike times and channels are never capped.
MAX_WAVEFORMS = 100_000


def is_cl1_recording(filename):
    """Return True if the file name looks like an HDF5 recording."""
    return str(filename).lower().endswith(CL1_EXTENSIONS)


def load_cl1_recording(source, max_waveforms=MAX_WAVEFORMS):
    """
    Load the detected spikes of a CL1 recording.

    ``source`` is a path or an uploaded file object.

    Returns the same three values as ``collect_cl_data``:
        spikes: DataFrame with timestamp_s and channel
        waveforms: list of waveform records
        metadata: recording information, with any ``import_warnings``

    timestamp_s is measured from the first frame of the recording.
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
        return _read_recording(file, name, max_waveforms)


def _read_recording(file, name, max_waveforms):

    warnings = []

    attributes = {
        key: _read_attribute(file.attrs, key)
        for key in file.attrs
    }

    table = file.get("spikes")

    if table is None:
        raise ValueError(
            "This file has no spikes table. It is not a CL1 recording, "
            "or it was recorded with include_spikes=False."
        )

    if (
        not isinstance(table, h5py.Dataset)
        or not {"timestamp", "channel"} <= set(table.dtype.names or ())
    ):
        raise ValueError(
            "The spikes table does not have the expected timestamp "
            "and channel columns."
        )

    if len(table) == 0:
        raise ValueError("This recording contains no detected spikes.")

    frames_per_second = _positive_number(
        attributes, "frames_per_second", "sampling_frequency"
    )

    if frames_per_second is None:
        raise ValueError(
            "The recording does not state its frames_per_second, so "
            "spike times cannot be converted to seconds."
        )

    duration_frames = _positive_number(attributes, "duration_frames")
    channel_count = _positive_number(attributes, "channel_count")

    # Integer frames are kept until the final division, so no
    # precision is lost on long recordings.
    frames = table.fields("timestamp")[:].astype(np.int64)
    channels = table.fields("channel")[:].astype(np.int64)

    frames = _frames_from_start(
        frames, attributes, duration_frames, warnings
    )

    inside = frames >= 0

    if duration_frames is not None:
        inside &= frames < duration_frames

    outside_count = int(np.count_nonzero(~inside))

    if outside_count:
        warnings.append(
            f"{outside_count:,} of {len(frames):,} spikes fall outside "
            "the stated recording time and were not imported."
        )

    if not inside.any():
        raise ValueError(
            "No spikes fall within the stated recording time. "
            "The timestamp format may differ from the documented one."
        )

    if channel_count is not None and channels.max() >= channel_count:
        warnings.append(
            f"Channel {channels.max()} was found, but the recording "
            f"states {int(channel_count)} channels numbered from 0."
        )

    rows = np.lexsort((channels, frames))
    rows = rows[inside[rows]]

    spikes = pd.DataFrame({
        "timestamp_s": frames[rows] / frames_per_second,
        "channel": channels[rows]
    })

    waveforms = _read_waveforms(
        table, rows, spikes, max_waveforms, warnings
    )

    file_format = attributes.get("file_format")
    version = (
        file_format.get("version")
        if isinstance(file_format, dict) else None
    )

    metadata = {
        "source": "CL1 HDF5 recording",
        "file_name": name,
        "file_format_version": version,
        # The SDK simulator marks its recordings with version "SDK".
        "simulator": version == "SDK",
        "sampling_rate_hz": frames_per_second,
        "channel_count": channel_count,
        "duration_s": (
            duration_frames / frames_per_second
            if duration_frames is not None else None
        ),
        "created_utc": attributes.get("created_utc"),
        "project_id": attributes.get("project_id"),
        "cell_batch_id": attributes.get("cell_batch_id"),
        "application": attributes.get("application"),
        "total_spikes": len(spikes),
        "waveform_count": len(waveforms),
        "stim_count": len(file["stims"]) if "stims" in file else None,
        "timestamp_unit": "seconds",
        "timestamp_conversion": (
            "frames from recording start / sampling_rate_hz"
        ),
        "import_warnings": warnings
    }

    return spikes, waveforms, metadata


def _frames_from_start(frames, attributes, duration_frames, warnings):
    """Make spike timestamps relative to the first recorded frame."""

    file_format = attributes.get("file_format")
    relative = (
        file_format.get("stim_and_spike_timestamps_relative_to_start")
        if isinstance(file_format, dict) else None
    )

    start = attributes.get("start_timestamp")

    if relative is None:
        # The SDK treats timestamps as relative when the flag is absent.
        # Only depart from that if the numbers rule it out.
        relative = not (
            start is not None
            and duration_frames is not None
            and frames.max() >= duration_frames
            and frames.min() >= start
            and frames.max() < start + duration_frames
        )

        warnings.append(
            "The file does not say how its spike timestamps are counted. "
            "They were read as "
            + (
                "frames from the start of the recording."
                if relative else "absolute device timestamps."
            )
        )

    if relative:
        return frames

    if start is None:
        raise ValueError(
            "Spike timestamps are absolute, but the recording does not "
            "state its start_timestamp."
        )

    return frames - int(start)


def _read_waveforms(table, rows, spikes, max_waveforms, warnings):
    """Read spike waveforms, in the same order as the spikes."""

    if "samples" not in table.dtype.names:
        warnings.append("This recording has no spike waveforms.")
        return []

    samples = table.fields("samples")[:max_waveforms]
    keep = rows < len(samples)

    if not keep.all():
        warnings.append(
            f"Only {np.count_nonzero(keep):,} of {len(rows):,} waveforms "
            "were loaded, to limit memory use. All spike times and "
            "channels were imported."
        )

    return [
        {
            "timestamp_s": float(timestamp_s),
            "channel": int(channel),
            "samples": samples[row]
        }
        for timestamp_s, channel, row in zip(
            spikes["timestamp_s"].to_numpy()[keep],
            spikes["channel"].to_numpy()[keep],
            rows[keep]
        )
    ]


def _positive_number(attributes, *names):
    """Return the first attribute that is a positive whole number."""

    for name in names:
        value = attributes.get(name)

        if isinstance(value, (int, float)) and value > 0:
            return int(value)

    return None


class _PlainUnpickler(pickle.Unpickler):
    """Unpickle built-in values only, so a file cannot run code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Blocked type: {module}.{name}")


def _read_attribute(attrs, name):
    """
    Read one HDF5 attribute as a plain Python value.

    Recordings are written with PyTables, which stores dictionaries such
    as file_format as pickled bytes. Unreadable values become None.
    """

    try:
        value = attrs[name]
    except (OSError, TypeError, ValueError):
        return None

    if isinstance(value, h5py.Empty):
        return ""

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, bytes):
        if value.startswith((b"(dp", b"(lp", b"\x80")):
            try:
                return _PlainUnpickler(io.BytesIO(value)).load()
            except Exception:
                return None

        return value.decode("utf-8", errors="replace")

    return value
