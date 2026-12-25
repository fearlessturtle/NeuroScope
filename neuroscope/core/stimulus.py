"""Responses to stimulation or other events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuroscope.core.spike_analysis import validate_spikes

RESPONSE_COLUMNS = [
    "channel", "before_hz", "after_hz", "change_hz", "z_score",
    "responding_percent", "median_latency_ms",
]


def usable_events(
    event_times_s: np.ndarray, start_s: float, end_s: float,
    before_s: float, after_s: float,
) -> np.ndarray:
    """Distinct event times whose whole window lies inside the recording."""
    times = np.unique(np.asarray(event_times_s, dtype=float))
    times = times[np.isfinite(times)]
    return times[(times - before_s >= start_s) & (times + after_s <= end_s)]


def merge_events(event_times_s: np.ndarray, gap_s: float) -> np.ndarray:
    """First event of each train whose events are at most ``gap_s`` apart."""
    times = np.unique(np.asarray(event_times_s, dtype=float))
    if len(times) == 0:
        return times
    return times[np.concatenate([[True], np.diff(times) > gap_s])]


def _relative(
    times: np.ndarray, events: np.ndarray, before_s: float, after_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Spike times relative to each event, and which event it was."""
    times = np.sort(times)
    first = np.searchsorted(times, events - before_s, side="left")
    last = np.searchsorted(times, events + after_s, side="left")
    parts = [times[a:b] - e for a, b, e in zip(first, last, events)]
    trial = np.repeat(np.arange(len(events)), last - first)
    return (np.concatenate(parts) if parts else np.empty(0)), trial


def peristimulus_histogram(
    spikes: pd.DataFrame,
    event_times_s: np.ndarray,
    before_s: float = 0.2,
    after_s: float = 0.5,
    bin_ms: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mean firing rate around events, and every spike with its event number.

    The rate sums all channels in ``spikes``. ``event_times_s`` should come
    from :func:`usable_events`, so that every event has a full window.
    """
    if before_s < 0 or after_s <= 0 or bin_ms <= 0:
        raise ValueError("The window and bin width must be positive.")
    events = np.asarray(event_times_s, dtype=float)
    if len(events) == 0:
        raise ValueError("No event has a full window inside the recording.")
    data = validate_spikes(spikes)
    relative, trial = _relative(
        data["timestamp_s"].to_numpy(), events, before_s, after_s
    )
    width = bin_ms / 1000
    # Bins meet at 0, so no bin mixes time before and after the event.
    edges = np.arange(
        -int(np.ceil(before_s / width - 1e-9)),
        int(np.ceil(after_s / width - 1e-9)) + 1,
    ) * width
    counts = np.histogram(relative, edges)[0]
    table = pd.DataFrame({
        "time_ms": (edges[:-1] + width / 2) * 1000,
        "spike_count": counts,
        "rate_hz": counts / len(events) / width,
    })
    return table, pd.DataFrame({"time_ms": relative * 1000, "event": trial})


def stimulus_response(
    spikes: pd.DataFrame,
    event_times_s: np.ndarray,
    channel_ids: list[int],
    before_s: float = 0.2,
    after_s: float = 0.2,
    blank_ms: float = 5.0,
) -> pd.DataFrame:
    """
    Compare each channel's rate before and after the events.

    Spikes in the first ``blank_ms`` after an event are left out, because a
    stimulation pulse causes an electrical artifact that can look like a
    spike. ``z_score`` is the mean change per event divided by its standard
    error. Many channels are compared, so some reach 2 by chance.
    """
    events = np.asarray(event_times_s, dtype=float)
    blank_s = blank_ms / 1000
    if len(events) < 2:
        raise ValueError("At least 2 events with a full window are needed.")
    if before_s <= 0 or after_s <= blank_s:
        raise ValueError("The windows are too short.")
    data = validate_spikes(spikes)
    times = {c: g.to_numpy() for c, g in data.groupby("channel")["timestamp_s"]}
    rows = []
    for channel in channel_ids:
        relative, trial = _relative(
            times.get(channel, np.empty(0)), events, before_s, after_s
        )
        early = relative < 0
        late = relative >= blank_s
        before = np.bincount(trial[early], minlength=len(events)) / before_s
        after = (
            np.bincount(trial[late], minlength=len(events))
            / (after_s - blank_s)
        )
        change = after - before
        error = change.std(ddof=1) / np.sqrt(len(events))
        first = pd.Series(relative[late]).groupby(trial[late]).min()
        rows.append((
            channel, before.mean(), after.mean(), change.mean(),
            change.mean() / error if error > 0 else np.nan,
            100 * np.mean(after > 0),
            1000 * first.median() if len(first) else np.nan,
        ))
    return pd.DataFrame(rows, columns=RESPONSE_COLUMNS)
