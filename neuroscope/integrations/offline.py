"""Open CSV, TSV and NumPy files as recordings."""

from __future__ import annotations

import io
import json
import os
import re
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from neuroscope.core.recording import (
    MEA,
    ORIGINS,
    OTHER,
    UNKNOWN,
    Recording,
    empty_spikes,
)
from neuroscope.integrations.files import (
    COLUMN_ALIASES,
    find_column,
    load_neural_file,
)

EVEN_STEP_TOLERANCE = 0.05


def _named(source: str | os.PathLike | BinaryIO) -> BinaryIO:
    """Open a path as a file that knows its name, like an upload."""
    if isinstance(source, (str, os.PathLike)):
        if not os.path.isfile(source):
            raise ValueError(f"File not found: {source}")
        with open(source, "rb") as file:
            data = io.BytesIO(file.read())
        data.name = os.path.basename(source)
        return data
    source.seek(0)
    return source


def open_table(
    source: str | os.PathLike | BinaryIO,
    time_unit: str = "seconds",
    sampling_rate_hz: float | None = None,
    content: str = "auto",
    units: str = "unknown",
    modality: str = OTHER,
) -> Recording:
    """
    Open a CSV or TSV file.

    Three layouts are recognised: one spike per row (time, channel), one
    sample per row (time, channel, voltage), and one time per row with a
    column for every channel.
    """
    file = _named(source)
    separator = "\t" if file.name.lower().endswith(".tsv") else ","
    header = [
        str(c).strip()
        for c in pd.read_csv(file, sep=separator, nrows=0).columns
    ]
    file.seek(0)
    if (
        content != "spike_events"
        and find_column(header, COLUMN_ALIASES["channel"]) is None
        and len(header) >= 2
    ):
        return _wide_table(
            file, separator, time_unit, sampling_rate_hz, units, modality
        )

    data, report = load_neural_file(
        file, time_unit=time_unit, sampling_rate_hz=sampling_rate_hz,
        content=content,
    )
    warnings = []
    if report["removed_records"]:
        warnings.append(
            f"{report['removed_records']:,} rows without a valid time or "
            "channel were left out."
        )
    if report["data_type"] == "spike_events":
        return Recording(
            name=file.name,
            source="CSV/TSV spike list",
            origin=UNKNOWN,
            modality=MEA if modality == OTHER else modality,
            sampling_rate_hz=sampling_rate_hz,
            spikes=data[["timestamp_s", "channel"]],
            source_metadata=report,
            warnings=warnings,
        )
    return _long_voltage(
        data, report, file.name, sampling_rate_hz, units, modality, warnings
    )


def _rate_from_times(times: np.ndarray, stated: float | None) -> float:
    if len(times) < 2:
        raise ValueError("At least 2 samples per channel are needed.")
    step = float(np.median(np.diff(times)))
    if step <= 0:
        raise ValueError("The sample times do not increase.")
    measured = 1 / step
    if stated and abs(measured - stated) / stated > EVEN_STEP_TOLERANCE:
        raise ValueError(
            f"The times in the file give {measured:g} Hz, not the "
            f"{stated:g} Hz entered. Check the time unit."
        )
    return float(stated) if stated else measured


def _regular(
    times: np.ndarray, values: np.ndarray, rate: float, warnings: list[str]
) -> tuple[np.ndarray, float]:
    """Put samples on an even time grid. Absent samples become NaN."""
    start = float(times[0])
    place = (times - start) * rate
    index = np.round(place).astype(np.int64)
    if np.abs(place - index).max() > 0.25 or (np.diff(index) <= 0).any():
        raise ValueError(
            "The samples are not evenly spaced in time. Resample the "
            "recording before importing it."
        )
    size = int(index[-1]) + 1
    if size > 4 * len(index) + 1000:
        raise ValueError(
            "Most samples are missing between the first and last time."
        )
    if size > len(index):
        warnings.append(
            f"{size - len(index):,} sample times are missing in the file."
        )
    grid = np.full((size, values.shape[1]), np.nan, dtype=np.float32)
    grid[index] = values
    return grid, start


def _voltage_recording(
    name: str, source: str, times: np.ndarray, values: np.ndarray,
    ids: list[int], names: list[str], rate: float, units: str,
    modality: str, metadata: dict[str, Any], warnings: list[str],
) -> Recording:
    signals, start = _regular(times, values, rate, warnings)
    missing = int(np.isnan(signals).sum())
    if missing:
        warnings.append(
            f"{missing:,} values are missing. Fill short gaps before "
            "filtering or frequency analysis."
        )
    if units == "unknown":
        warnings.append(
            "The file does not state its voltage unit, so amplitudes are "
            "shown in the file's own scale."
        )
    return Recording(
        name=name, source=source, origin=UNKNOWN, modality=modality,
        signals=signals, channel_ids=ids, sampling_rate_hz=rate,
        signal_start_s=start, units=units, start_s=start,
        stated_duration_s=len(signals) / rate,
        channel_metadata=pd.DataFrame({
            "channel": ids, "name": names, "role": "recording",
        }),
        source_metadata=metadata, warnings=warnings,
    )


def _long_voltage(
    data: pd.DataFrame, report: dict[str, Any], name: str,
    stated_rate: float | None, units: str, modality: str,
    warnings: list[str],
) -> Recording:
    repeated = data.duplicated(["timestamp_s", "channel"]).sum()
    if repeated:
        raise ValueError(
            f"{repeated:,} samples share their time and channel with another."
        )
    table = data.pivot(
        index="timestamp_s", columns="channel", values="voltage"
    )
    first = data[data["channel"] == table.columns[0]]["timestamp_s"]
    rate = _rate_from_times(np.sort(first.to_numpy()), stated_rate)
    ids = [int(c) for c in table.columns]
    return _voltage_recording(
        name, "CSV/TSV voltage recording", table.index.to_numpy(),
        table.to_numpy(), ids, [str(c) for c in ids], rate, units,
        modality, report, warnings,
    )


def _wide_table(
    file: BinaryIO, separator: str, time_unit: str,
    stated_rate: float | None, units: str, modality: str,
) -> Recording:
    table = pd.read_csv(file, sep=separator)
    table.columns = [str(c).strip() for c in table.columns]
    if table.empty:
        raise ValueError("The uploaded file is empty.")
    time_column = find_column(table.columns, COLUMN_ALIASES["timestamp"])
    if time_column is None:
        raise ValueError("Timestamp column not found.")
    names = [c for c in table.columns if c != time_column]
    values = table.apply(pd.to_numeric, errors="coerce")
    names = [c for c in names if values[c].notna().any()]
    if not names:
        raise ValueError("No numeric channel columns were found.")
    warnings = []
    left_out = table.shape[1] - 1 - len(names)
    if left_out:
        warnings.append(f"{left_out} columns without numbers were left out.")

    factors = {"seconds": 1.0, "milliseconds": 1e-3, "microseconds": 1e-6}
    if time_unit == "samples":
        if not stated_rate or not stated_rate > 0:
            raise ValueError(
                "A positive sampling rate is required for timestamps in "
                "samples."
            )
        factors["samples"] = 1 / stated_rate
    if time_unit not in factors:
        raise ValueError("Unsupported time unit.")
    good = np.isfinite(values[time_column].to_numpy(float))
    values = values[good].sort_values(time_column)
    times = values[time_column].to_numpy(float) * factors[time_unit]

    # Use the numbers in names like "ch12" only if every name has its own.
    numbers = [re.search(r"\d+$", str(n)) for n in names]
    ids = [int(m.group()) for m in numbers if m]
    if len(ids) != len(names) or len(set(ids)) != len(ids):
        ids = list(range(len(names)))
    return _voltage_recording(
        file.name, "CSV/TSV voltage recording", times,
        values[names].to_numpy(float), ids, names,
        _rate_from_times(times, stated_rate), units, modality,
        {"columns": list(table.columns)}, warnings,
    )


def open_numpy(
    source: str | os.PathLike | BinaryIO,
    sampling_rate_hz: float | None = None,
    units: str = "unknown",
    modality: str = OTHER,
    channels_first: bool | None = None,
) -> Recording:
    """
    Open a .npy signal array, or a .npz file exported by NeuroScope.

    A plain array holds no sampling rate, so it must be given. The longer
    side is taken as time unless ``channels_first`` says otherwise. Files
    that contain Python objects are refused, because loading them could run
    code.
    """
    file = _named(source)
    try:
        loaded = np.load(file, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            return _open_npz(
                {k: loaded[k] for k in loaded.files}, file.name,
                sampling_rate_hz, units, modality,
            )
    except (ValueError, OSError, EOFError) as error:
        if "sampling rate" in str(error).lower():
            raise
        raise ValueError(
            f"{file.name} could not be read as a NumPy file: {error}"
        ) from error
    return _from_array(
        loaded, file.name, sampling_rate_hz, units, modality, channels_first
    )


def _from_array(
    values: np.ndarray, name: str, rate: float | None, units: str,
    modality: str, channels_first: bool | None,
) -> Recording:
    if not rate:
        raise ValueError(
            "A NumPy array does not state its sampling rate. Enter it to "
            "import the file."
        )
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not np.issubdtype(values.dtype, np.number):
        raise ValueError("The array must be numeric, with 1 or 2 dimensions.")
    if np.iscomplexobj(values):
        raise ValueError("Complex signals are not supported.")
    warnings = []
    if channels_first is None:
        channels_first = values.shape[0] < values.shape[1]
        warnings.append(
            f"Read as {max(values.shape):,} samples of "
            f"{min(values.shape)} channels, because the longer side is "
            "usually time."
        )
    if channels_first:
        values = values.T
    if units == "unknown":
        warnings.append("The voltage unit is not stated.")
    return Recording(
        name=name, source="NumPy array", origin=UNKNOWN, modality=modality,
        signals=values.astype(np.float32), sampling_rate_hz=float(rate),
        units=units, warnings=warnings,
    )


def _csv_table(data: dict[str, np.ndarray], key: str) -> pd.DataFrame | None:
    return pd.read_csv(io.StringIO(str(data[key]))) if key in data else None


def _open_npz(
    data: dict[str, np.ndarray], name: str, rate: float | None,
    units: str, modality: str,
) -> Recording:
    if "metadata_json" not in data:
        if "signals" not in data:
            raise ValueError(
                "The file has no array called 'signals'. It holds: "
                + ", ".join(data)
            )
        stated = data.get("sampling_rate_hz")
        return _from_array(
            data["signals"], name,
            rate or (float(stated) if stated is not None else None),
            units, modality, None,
        )
    facts = json.loads(str(data["metadata_json"]))
    spikes = empty_spikes()
    if "spike_times_s" in data:
        spikes = pd.DataFrame({
            "timestamp_s": data["spike_times_s"].astype(float),
            "channel": data["spike_channels"].astype(int),
        })
    origin = facts.get("origin")
    return Recording(
        name=facts.get("name", name),
        source=facts.get("data_source", "NeuroScope export"),
        origin=origin if origin in ORIGINS else UNKNOWN,
        modality=facts.get("modality", OTHER),
        signals=data.get("signals"),
        channel_ids=[int(c) for c in facts.get("channel_ids", [])],
        sampling_rate_hz=facts.get("sampling_rate_hz"),
        signal_start_s=float(data.get("signal_start_s", 0.0)),
        start_s=facts.get("start_s", 0.0),
        units=facts.get("units", "unknown"),
        spikes=spikes,
        stated_duration_s=(
            None if facts.get("duration_is_estimated")
            else facts.get("duration_s")
        ),
        timestamps_s=data.get("timestamps_s"),
        events=_csv_table(data, "events_csv"),
        channel_metadata=_csv_table(data, "channels_csv"),
        device=facts.get("device", {}),
        source_metadata=facts.get("source_metadata", {}),
        warnings=list(facts.get("warnings", [])),
        history=list(facts.get("processing_history", [])),
    )
