import numpy as np
import pandas as pd
import pytest

from neuroscope.integrations.live_monitor import calculate_live_channel_rates
from neuroscope.visualization.electrode_map import (
    channel_activity_stats,
    create_electrode_map,
)

# Default MEA channel layout from the Cortical Labs API documentation
# (notebook CL-00): numbered down the columns.
LAYOUT = np.array([
    [0, 8, 16, 24, 32, 40, 48, 56],
    [1, 9, 17, 25, 33, 41, 49, 57],
    [2, 10, 18, 26, 34, 42, 50, 58],
    [3, 11, 19, 27, 35, 43, 51, 59],
    [4, 12, 20, 28, 36, 44, 52, 60],
    [5, 13, 21, 29, 37, 45, 53, 61],
    [6, 14, 22, 30, 38, 46, 54, 62],
    [7, 15, 23, 31, 39, 47, 55, 63],
])


def drawn_layout(fig):
    """Read the channel numbers back from the figure, top row first."""
    trace = fig.data[0]
    grid = np.full((8, 8), -1)
    for x, y, label in zip(trace.x, trace.y, trace.text):
        grid[7 - int(y), int(x)] = int(label)
    return grid


def test_map_matches_the_documented_layout(spikes):
    fig = create_electrode_map(channel_activity_stats(spikes))
    np.testing.assert_array_equal(drawn_layout(fig), LAYOUT)


def test_files_numbered_1_to_64_use_the_same_layout():
    data = pd.DataFrame({
        "timestamp_s": np.arange(64) / 10, "channel": np.arange(1, 65),
    })
    fig = create_electrode_map(channel_activity_stats(data))
    np.testing.assert_array_equal(drawn_layout(fig), LAYOUT + 1)


def test_live_map_matches_the_documented_layout(spikes):
    stats = calculate_live_channel_rates(spikes, window_s=2.0)
    fig = create_electrode_map(stats)
    np.testing.assert_array_equal(drawn_layout(fig), LAYOUT)


def test_live_rates_count_only_the_latest_window(spikes):
    stats = calculate_live_channel_rates(spikes, window_s=2.0)
    stats = stats.set_index("channel")
    # Channel 1 fires at 8.0, 8.5, 9.0, 9.5 and 10.0 seconds
    assert stats.loc[1, "spike_count"] == 5
    assert stats.loc[1, "firing_rate_hz"] == pytest.approx(2.5)


def test_3d_positions_match_the_same_layout(mea):
    from neuroscope.integrations.synthetic import synthetic_mea
    from neuroscope.visualization.neural_3d import channel_positions
    places, real = channel_positions(
        synthetic_mea(1, include_signals=False)
    )
    assert real
    for row in range(8):
        for col in range(8):
            assert places[int(LAYOUT[row, col])] == (row, col)
    assert channel_positions(mea)[0].keys() == set(mea.channel_ids)
