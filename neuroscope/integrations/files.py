
import pandas as pd
import numpy as np


COLUMN_ALIASES = {
    "timestamp": [
        "timestamp_s", "timestamp", "time",
        "time_s", "seconds", "t"
    ],
    "channel": [
        "channel", "electrode", "electrode_id",
        "channel_id", "well", "unit"
    ],
    "voltage": [
        "voltage", "voltage_uv", "voltage_mv",
        "amplitude", "signal", "value"
    ]
}


def find_column(columns, aliases):
    lookup = {
        str(column).strip().lower(): column
        for column in columns
    }

    for alias in aliases:
        if alias in lookup:
            return lookup[alias]

    return None


def load_neural_file(
    file,
    time_unit="seconds",
    sampling_rate_hz=None,
    content="auto"
):
    """
    Load a CSV or TSV file of spike events or voltage samples.

    time_unit: seconds, milliseconds, microseconds or samples.
    sampling_rate_hz: required when time_unit is "samples".
    content: "spike_events", "continuous", or "auto", which treats
        any file with a voltage column as a continuous recording.

    Returns:
        data, report
    """

    if content not in ("auto", "spike_events", "continuous"):
        raise ValueError("Unsupported content type.")

    filename = file.name.lower()

    if filename.endswith(".csv"):
        raw = pd.read_csv(file)

    elif filename.endswith(".tsv"):
        raw = pd.read_csv(file, sep="\t")

    else:
        raise ValueError(
            "Supported formats: CSV and TSV."
        )

    if raw.empty:
        raise ValueError("The uploaded file is empty.")

    raw.columns = [
        str(c).strip() for c in raw.columns
    ]

    timestamp_col = find_column(
        raw.columns,
        COLUMN_ALIASES["timestamp"]
    )

    channel_col = find_column(
        raw.columns,
        COLUMN_ALIASES["channel"]
    )

    voltage_col = find_column(
        raw.columns,
        COLUMN_ALIASES["voltage"]
    )

    if timestamp_col is None:
        raise ValueError(
            "Timestamp column not found."
        )

    if channel_col is None:
        raise ValueError(
            "Channel/electrode column not found."
        )

    if content == "spike_events":
        voltage_col = None

    elif content == "continuous" and voltage_col is None:
        raise ValueError(
            "Voltage column not found."
        )

    if voltage_col is not None:
        data_type = "continuous"
    else:
        data_type = "spike_events"

    selected = [timestamp_col, channel_col]

    if voltage_col is not None:
        selected.append(voltage_col)

    data = raw[selected].copy()

    data.columns = (
        ["timestamp", "channel"]
        + (["voltage"] if voltage_col else [])
    )

    for column in data.columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    original_count = len(data)

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(
        subset=["timestamp", "channel"]
    )

    removed_rows = original_count - len(data)

    if data.empty:
        raise ValueError(
            "No valid timestamp/channel records found."
        )

    if (data["timestamp"] < 0).any():
        raise ValueError(
            "Negative timestamps are not supported."
        )

    if (data["channel"] < 0).any():
        raise ValueError(
            "Negative channel identifiers found."
        )

    if not np.allclose(
        data["channel"],
        np.round(data["channel"])
    ):
        raise ValueError(
            "Channel identifiers must be integers."
        )

    data["channel"] = data["channel"].astype(int)

    if voltage_col is not None:
        data = data.dropna(subset=["voltage"])

        if data.empty:
            raise ValueError(
                "No valid voltage measurements found."
            )

    unit_factors = {
        "seconds": 1.0,
        "milliseconds": 0.001,
        "microseconds": 0.000001
    }

    if time_unit == "samples":

        if not sampling_rate_hz or not sampling_rate_hz > 0:
            raise ValueError(
                "A positive sampling rate is required "
                "for timestamps in samples."
            )

        unit_factors["samples"] = 1.0 / sampling_rate_hz

    if time_unit not in unit_factors:
        raise ValueError("Unsupported time unit.")

    data["timestamp_s"] = (
        data["timestamp"] * unit_factors[time_unit]
    )

    data = data.drop(
        columns=["timestamp"]
    )

    data = data.sort_values(
        ["timestamp_s", "channel"]
    ).reset_index(drop=True)

    report = {
        "data_type": data_type,
        "total_records": len(data),
        "removed_records": removed_rows,
        "channel_count": data["channel"].nunique(),
        "channels": sorted(
            data["channel"].unique().tolist()
        ),
        "start_time_s": float(
            data["timestamp_s"].min()
        ),
        "end_time_s": float(
            data["timestamp_s"].max()
        )
    }

    if data_type == "continuous":
        intervals = (
            data.sort_values(
                ["channel", "timestamp_s"]
            )
            .groupby("channel")["timestamp_s"]
            .diff()
        )

        median_interval = intervals[
            intervals > 0
        ].median()

        report["estimated_sampling_rate_hz"] = (
            float(1 / median_interval)
            if pd.notna(median_interval)
            else None
        )

    return data, report
