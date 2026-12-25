"""
Write a SYNTHETIC recording in the CL1 HDF5 layout.

The spikes are generated here. They are not a biological measurement and
do not come from a CL1. The tables match those of cl-sdk 1.0.1.

    python tests/make_synthetic_recording.py
"""

from pathlib import Path

import numpy as np
import tables


FRAMES_PER_SECOND = 25_000
CHANNEL_COUNT = 64
START_TIMESTAMP = 1_234_567
SAMPLE_FILE = (
    Path(__file__).parent / "data" / "SYNTHETIC_cl1_recording.h5"
)

RELATIVE = {
    "version": "SYNTHETIC",
    "stim_and_spike_timestamps_relative_to_start": True
}
ABSOLUTE = {
    "version": "SYNTHETIC",
    "stim_and_spike_timestamps_relative_to_start": False
}


class SpikeRow(tables.IsDescription):
    timestamp = tables.Int64Col(pos=0)
    channel = tables.UInt8Col(pos=1)
    samples = tables.Float32Col(shape=(75,))


class SpikeRowNoSamples(tables.IsDescription):
    timestamp = tables.Int64Col(pos=0)
    channel = tables.UInt8Col(pos=1)


class StimRow(tables.IsDescription):
    timestamp = tables.Int64Col(pos=0)
    channel = tables.UInt8Col(pos=1)


def waveform(amplitude_uv):
    """A spike shape: 25 samples before the trigger and 50 from it."""
    t = np.arange(-25, 50)
    return (
        -amplitude_uv * np.exp(-((t - 4) / 4) ** 2)
        + 0.3 * amplitude_uv * np.exp(-((t - 16) / 8) ** 2)
    ).astype(np.float32)


def write_recording(
    path,
    spikes,
    duration_frames,
    stims=(),
    file_format=RELATIVE,
    include_spikes=True,
    include_waveforms=True,
    include_raw_samples=False,
    **attributes
):
    """
    Write a recording from (timestamp_frames, channel) pairs.

    Timestamps are written exactly as given. Spike number i has a peak
    of about 50 + i % 50 µV. Pass an attribute as None to leave it out.
    """

    root_attributes = {
        "application": {"label": "SYNTHETIC - not a real recording"},
        "hostname": "synthetic",
        "project_id": "synthetic",
        "cell_batch_id": "synthetic",
        "created_utc": "2025-01-01T00:00:00+00:00",
        "git_hash": "",
        "channel_count": CHANNEL_COUNT,
        "sampling_frequency": FRAMES_PER_SECOND,
        "frames_per_second": FRAMES_PER_SECOND,
        "uV_per_sample_unit": 0.195,
        "start_timestamp": START_TIMESTAMP,
        "end_timestamp": START_TIMESTAMP + duration_frames,
        "duration_frames": duration_frames,
        "duration_seconds": duration_frames / FRAMES_PER_SECOND,
        "file_format": file_format,
        **attributes
    }

    with tables.open_file(str(path), mode="w") as file:

        for key, value in root_attributes.items():
            if value is not None:
                file.root._v_attrs[key] = value

        if include_spikes:
            table = file.create_table(
                "/", "spikes",
                SpikeRow if include_waveforms else SpikeRowNoSamples
            )

            for index, (timestamp, channel) in enumerate(spikes):
                row = table.row
                row["timestamp"] = timestamp
                row["channel"] = channel
                if include_waveforms:
                    row["samples"] = waveform(50 + index % 50)
                row.append()

            table.flush()

        table = file.create_table("/", "stims", StimRow)

        for timestamp, channel in stims:
            row = table.row
            row["timestamp"] = timestamp
            row["channel"] = channel
            row.append()

        table.flush()

        if include_raw_samples:
            samples = file.create_earray(
                "/", "samples", tables.Int16Atom(),
                shape=(0, CHANNEL_COUNT), chunkshape=(256, CHANNEL_COUNT)
            )
            samples.append(
                np.zeros((duration_frames, CHANNEL_COUNT), dtype=np.int16)
            )

        file.create_group("/", "data_stream")

    return path


def sample_spikes(duration_s=20, seed=42):
    """Background spikes, plus a burst on channels 8-15 every 4 s."""

    rng = np.random.default_rng(seed)
    duration_frames = duration_s * FRAMES_PER_SECOND
    spikes = set()

    for channel in range(CHANNEL_COUNT):
        count = rng.poisson(rng.uniform(0.2, 2.0) * duration_s)
        for frame in rng.integers(0, duration_frames, count):
            spikes.add((int(frame), channel))

    for burst_s in range(2, duration_s, 4):
        for channel in range(8, 16):
            for number in range(6):
                jitter = int(rng.integers(0, 100))
                frame = burst_s * FRAMES_PER_SECOND + number * 500 + jitter
                spikes.add((frame, channel))

    return sorted(spikes), duration_frames


if __name__ == "__main__":
    spikes, duration_frames = sample_spikes()
    SAMPLE_FILE.parent.mkdir(exist_ok=True)
    write_recording(SAMPLE_FILE, spikes, duration_frames)
    print(f"Wrote {len(spikes)} synthetic spikes to {SAMPLE_FILE}")
