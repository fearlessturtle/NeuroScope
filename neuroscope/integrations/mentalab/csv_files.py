"""
Open CSV files recorded with explorepy or the Explore Desktop app.

explorepy itself is not needed. A recording is a set of files that share a
name: ``x_ExG.csv`` (the signal), ``x_Meta.csv`` (sampling rate and units)
and ``x_Marker.csv`` (events).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from neuroscope.core.recording import EEG, UNKNOWN, Recording

SOURCE_NAME = "Mentalab Explore CSV"


def is_explore_csv(name: str) -> bool:
    return str(name).lower().endswith("_exg.csv")


def open_explore_csv(
    exg: str | os.PathLike | BinaryIO,
    meta: str | os.PathLike | BinaryIO | None = None,
    marker: str | os.PathLike | BinaryIO | None = None,
    modality: str = EEG,
) -> Recording:
    """
    Load the signal in microvolts.

    Given a path, the companion files are looked up next to it. Without a
    Meta file, the sampling rate is worked out from the timestamps.
    """
    if isinstance(exg, (str, os.PathLike)):
        path = Path(exg).expanduser()
        if not path.is_file():
            raise ValueError(f"File not found: {path}")
        name = path.name
        stem = str(path)[: -len("_ExG.csv")]
        if is_explore_csv(name):
            meta = meta or _existing(stem + "_Meta.csv")
            marker = marker or _existing(stem + "_Marker.csv")
        exg = path
    else:
        name = getattr(exg, "name", "recording_ExG.csv")

    table = pd.read_csv(exg)
    table.columns = [str(c).strip() for c in table.columns]
    if "TimeStamp" not in table.columns or table.shape[1] < 2:
        raise ValueError(
            "This is not an Explore ExG file: it needs a TimeStamp column "
            "and at least one channel."
        )
    table = table.apply(pd.to_numeric, errors="coerce")
    table = table.dropna(subset=["TimeStamp"])
    times = table["TimeStamp"].to_numpy(dtype=float)
    if len(times) < 2 or not (np.diff(times) >= 0).all():
        raise ValueError("The timestamps are missing or run backwards.")

    # Packets share their timestamps, so the mean step is the safe estimate.
    span = times[-1] - times[0]
    measured = (len(times) - 1) / span if span > 0 else None
    details = _meta(meta)
    stated = details.get("sr")
    warnings = []
    if isinstance(stated, (int, float)) and stated > 0:
        rate = float(stated)
        if measured and abs(measured - rate) / rate > 0.01:
            warnings.append(
                f"The file states {rate:g} Hz, but its timestamps give "
                f"{measured:.1f} Hz. Samples may be missing."
            )
    elif measured:
        rate = float(measured)
        warnings.append(
            f"There is no Meta file. The sampling rate, {rate:.1f} Hz, was "
            "worked out from the timestamps."
        )
    else:
        raise ValueError("The sampling rate cannot be determined.")

    names = [c for c in table.columns if c != "TimeStamp"]
    unit = str(details.get("ExGUnits", "uV")).strip().lower()
    scale = {"uv": 1.0, "\u00b5v": 1.0, "\u03bcv": 1.0, "mv": 1e3, "v": 1e6}
    if unit not in scale:
        warnings.append(f"Unknown unit '{unit}' was read as microvolts.")
    return Recording(
        name=name,
        source=SOURCE_NAME,
        origin=UNKNOWN,
        modality=modality,
        signals=table[names].to_numpy(dtype=np.float32)
        * np.float32(scale.get(unit, 1.0)),
        channel_ids=list(range(len(names))),
        sampling_rate_hz=rate,
        units="uV",
        events=_markers(marker, times[0]),
        stated_duration_s=len(times) / rate,
        device={
            "vendor": "Mentalab", "model": details.get("Device", "Explore")
        },
        channel_metadata=pd.DataFrame({
            "channel": range(len(names)), "name": names, "role": "recording",
        }),
        source_metadata={**details, "first_timestamp_s": float(times[0])},
        warnings=warnings,
    )


def _existing(path: str) -> str | None:
    return path if os.path.isfile(path) else None


def _meta(source: Any) -> dict[str, Any]:
    if source is None:
        return {}
    table = pd.read_csv(source)
    if table.empty:
        return {}
    return {
        str(k).strip(): v.item() if isinstance(v, np.generic) else v
        for k, v in table.iloc[0].items()
    }


def _markers(source: Any, start: float) -> pd.DataFrame | None:
    if source is None:
        return None
    table = pd.read_csv(source)
    if table.empty or "TimeStamp" not in table.columns:
        return None
    label = next((c for c in ("Code", "code") if c in table.columns), None)
    return pd.DataFrame({
        "timestamp_s": table["TimeStamp"] - start,
        "event": table[label].astype(str) if label else "marker",
    })
