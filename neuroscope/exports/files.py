"""Recordings and results as CSV, JSON, NumPy and zip."""

from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from neuroscope import __version__
from neuroscope.core.methods import DISCLAIMER
from neuroscope.core.pipeline import AnalysisResult
from neuroscope.core.recording import Recording

# Beyond this a CSV file is slow to write and to open. NumPy has no limit.
MAX_CSV_VALUES = 5_000_000


def _plain(value: Any) -> Any:
    """Turn NumPy and pandas values into JSON types. NaN becomes null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def to_json(value: Any) -> bytes:
    return json.dumps(
        _plain(value), indent=2, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def metadata(
    recording: Recording, settings: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Origin, recording facts and settings that belong with every export."""
    return {
        **recording.summary(),
        "source_metadata": recording.source_metadata,
        "analysis_settings": settings or {},
        "exported_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "software": f"NeuroScope {__version__}",
        "disclaimer": DISCLAIMER,
    }


def safe_name(name: str) -> str:
    """A file name that works on Windows, macOS and Linux."""
    text = re.sub(r"[^\w.-]+", "_", name, flags=re.ASCII).strip("._")
    return text[:80] or "recording"


def table_csv(table: pd.DataFrame) -> bytes:
    """
    A table as CSV. Matrices keep their channel labels in the first column.

    Text that a spreadsheet would run as a formula gets a leading quote.
    """
    matrix = not isinstance(table.index, pd.RangeIndex)
    table = table.copy()
    for name in table.select_dtypes(exclude="number").columns:
        table[name] = table[name].map(
            lambda v: f"'{v}"
            if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
        )
    return table.to_csv(
        index=matrix, index_label="channel" if matrix else None,
        float_format="%.10g",
    ).encode("utf-8")


def signals_csv(recording: Recording) -> bytes:
    """One row per sample: the time and one column per channel."""
    if not recording.has_signals:
        raise ValueError("This recording has no signal.")
    if recording.signals.size > MAX_CSV_VALUES:
        raise ValueError(
            f"The signal has {recording.signals.size:,} values, too many for "
            "CSV. Use NumPy, or select fewer channels or a shorter time."
        )
    table = pd.DataFrame(
        recording.signals,
        columns=[f"ch{c}" for c in recording.channel_ids],
    )
    table.insert(0, "timestamp_s", recording.times())
    return table.to_csv(index=False, float_format="%.9g").encode("utf-8")


def recording_npz(
    recording: Recording, settings: dict[str, Any] | None = None
) -> bytes:
    """Signals, spikes, events and metadata. NeuroScope can open it again."""
    arrays: dict[str, Any] = {
        "metadata_json": np.array(
            to_json(metadata(recording, settings)).decode("utf-8")
        ),
        "signal_start_s": np.array(recording.signal_start_s),
        "spike_times_s": recording.spikes["timestamp_s"].to_numpy(float),
        "spike_channels": recording.spikes["channel"].to_numpy(np.int64),
        "channel_ids": np.array(recording.channel_ids, dtype=np.int64),
    }
    if recording.sampling_rate_hz:
        arrays["sampling_rate_hz"] = np.array(recording.sampling_rate_hz)
    if recording.has_signals:
        arrays["signals"] = recording.signals
    if recording.timestamps_s is not None:
        arrays["timestamps_s"] = recording.timestamps_s
    if recording.events is not None:
        arrays["events_csv"] = np.array(recording.events.to_csv(index=False))
    if recording.channel_metadata is not None:
        arrays["channels_csv"] = np.array(
            recording.channel_metadata.to_csv(index=False)
        )
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def spectrum_table(result: AnalysisResult) -> pd.DataFrame:
    if result.spectrum is None:
        raise ValueError("There is no spectrum for this recording.")
    frequencies, power = result.spectrum
    table = pd.DataFrame(
        power, columns=[f"ch{c}" for c in result.channels]
    )
    table.insert(0, "frequency_hz", frequencies)
    return table


def waveforms_table(recording: Recording) -> pd.DataFrame:
    """One row per waveform. Samples are separated by spaces."""
    return pd.DataFrame({
        "timestamp_s": [w["timestamp_s"] for w in recording.waveforms],
        "channel": [w["channel"] for w in recording.waveforms],
        "samples": [
            " ".join(f"{v:.6g}" for v in np.ravel(w["samples"]))
            for w in recording.waveforms
        ],
    })


def results_json(result: AnalysisResult) -> bytes:
    """Metadata, summary values and all but the longest tables."""
    return to_json({
        "metadata": metadata(result.recording, result.settings.as_dict()),
        "summary": result.values,
        "not_analysed": result.skipped,
        "tables": {
            name: (
                {
                    "channels": list(table.index),
                    "values": table.to_numpy().tolist(),
                } if name == "connectivity"
                else table.to_dict("records")
            )
            for name, table in result.tables.items() if len(table) <= 5_000
        },
        "tables_left_out": [
            name for name, table in result.tables.items() if len(table) > 5_000
        ],
    })


def bundle(
    result: AnalysisResult, figures: dict[str, bytes] | None = None,
    report: bytes | None = None, include_recording: bool = True,
) -> bytes:
    """A zip with every table, the metadata, and optional figures."""
    recording = result.recording
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("metadata.json", to_json(
            metadata(recording, result.settings.as_dict())
        ))
        archive.writestr("summary.json", to_json({
            "summary": result.values, "not_analysed": result.skipped,
        }))
        for name, table in result.tables.items():
            archive.writestr(f"tables/{name}.csv", table_csv(table))
        if result.spectrum is not None:
            archive.writestr(
                "tables/power_spectrum.csv", table_csv(spectrum_table(result))
            )
        if recording.waveforms:
            archive.writestr(
                "tables/waveforms.csv", table_csv(waveforms_table(recording))
            )
        if include_recording:
            archive.writestr("recording.npz", recording_npz(
                recording, result.settings.as_dict()
            ))
        for name, image in (figures or {}).items():
            archive.writestr(f"figures/{name}.png", image)
        if report is not None:
            archive.writestr("report.pdf", report)
    return buffer.getvalue()
