
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from neuroscope.visualization.theme import ACCENT, SEQUENTIAL, style


def channel_position(channel, one_based=False):
    """
    Convert channel ID to an 8x8 grid position.

    The default CL1 layout numbers channels down each column:
    0-7 in the first column, 8-15 in the second, and so on
    (see cl-api-doc/CL-00. Hello, Neurons.ipynb).
    """
    index = int(channel) - (1 if one_based else 0)

    if index < 0 or index >= 64:
        return None

    row = index % 8
    col = index // 8

    return row, col


def channel_activity_stats(spikes, start_s=None, end_s=None):
    """
    Calculate spike counts and firing rates for 64 channels
    in the selected time interval.
    """
    if spikes is None or spikes.empty:
        raise ValueError("No spike data available.")

    required = {"timestamp_s", "channel"}
    if not required.issubset(spikes.columns):
        raise ValueError("Spikes must contain timestamp_s and channel.")

    data = spikes.copy()
    data["timestamp_s"] = pd.to_numeric(
        data["timestamp_s"], errors="coerce"
    )
    data["channel"] = pd.to_numeric(
        data["channel"], errors="coerce"
    )
    data = data.dropna(subset=["timestamp_s", "channel"])

    if data.empty:
        raise ValueError("No valid spike records found.")

    data["channel"] = data["channel"].astype(int)

    if start_s is None:
        start_s = float(data["timestamp_s"].min())

    if end_s is None:
        end_s = float(data["timestamp_s"].max())

    if end_s <= start_s:
        raise ValueError("End time must be greater than start time.")

    selected = data[
        (data["timestamp_s"] >= start_s)
        & (data["timestamp_s"] <= end_s)
    ]

    channels = sorted(data["channel"].unique())

    # Detect common zero-based (0-63) or one-based (1-64) IDs.
    one_based = (
        0 not in channels
        and 64 in channels
        and min(channels) >= 1
        and max(channels) <= 64
    )

    # For incomplete one-based datasets without channel 64,
    # retain the IDs as zero-based unless the data proves otherwise.
    counts = selected.groupby("channel").size().to_dict()

    rows = []

    for channel in range(64):
        original_channel = channel + (1 if one_based else 0)
        count = int(counts.get(original_channel, 0))

        position = channel_position(original_channel, one_based)

        if position is None:
            continue

        row, col = position

        rows.append({
            "channel": original_channel,
            "row": row,
            "col": col,
            "spike_count": count,
            "firing_rate_hz": count / (end_s - start_s)
        })

    return pd.DataFrame(rows)


def create_electrode_map(stats):
    """Create an interactive 8x8 electrode activity map."""

    if stats is None or stats.empty:
        raise ValueError("No channel statistics to visualize.")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=stats["col"],
            y=7 - stats["row"],
            mode="markers+text",
            text=stats["channel"].astype(str),
            textposition="middle center",
            customdata=np.column_stack([
                stats["spike_count"],
                stats["firing_rate_hz"]
            ]),
            hovertemplate=(
                "<b>Channel %{text}</b><br>"
                "Spike count: %{customdata[0]}<br>"
                "Firing rate: %{customdata[1]:.2f} Hz"
                "<extra></extra>"
            ),
            # Pale fills need dark numbers.
            textfont=dict(color=[
                "#0B0B0B" if share > 0.6 else "#E8EEF7" for share in
                stats["spike_count"] / max(1, stats["spike_count"].max())
            ]),
            marker=dict(
                symbol="square",
                size=48,
                color=stats["spike_count"],
                colorscale=SEQUENTIAL,
                showscale=True,
                colorbar=dict(title="Spike Count"),
                line=dict(color="#DCEBFF", width=1.5),
                cmin=0,
                opacity=0.95
            ),
            name="Electrodes"
        )
    )

    style(fig, "Activity by electrode", height=600)
    fig.update_xaxes(visible=False, range=[-0.7, 7.7])
    fig.update_yaxes(
        visible=False, range=[-0.7, 7.7], scaleanchor="x", scaleratio=1
    )

    return fig


def create_channel_timeline(spikes, channel, start_s, end_s, bins=50):
    """Create a spike-count timeline for one selected channel."""

    selected = spikes[
        (spikes["channel"] == channel)
        & (spikes["timestamp_s"] >= start_s)
        & (spikes["timestamp_s"] <= end_s)
    ]

    if end_s <= start_s:
        raise ValueError("Invalid time interval.")

    counts, edges = np.histogram(
        selected["timestamp_s"].to_numpy(),
        bins=bins,
        range=(start_s, end_s)
    )

    centers = (edges[:-1] + edges[1:]) / 2

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=centers,
            y=counts,
            marker_color=ACCENT,
            name="Spike Count",
            hovertemplate=(
                "Time: %{x:.3f} s<br>"
                "Spikes: %{y}<extra></extra>"
            )
        )
    )

    style(
        fig, f"Channel {channel}, activity over time", "Time (s)",
        "Spikes per bin", 320
    )

    return fig
