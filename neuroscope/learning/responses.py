"""What followed every stimulus of a protocol."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroscope.core.recording import Recording
from neuroscope.learning.protocol import Protocol
from neuroscope.learning.stimuli import USABLE

BLANK_MS = 3.0        # the electrical artifact of a pulse
WINDOW_MS = 60.0      # after the last pulse of a stimulus
BEFORE_S = 1.0        # spontaneous activity ahead of a stimulus


@dataclass(frozen=True)
class Responses:
    """
    ``trials`` has one row per stimulus: spikes, evoked spikes, latency and
    answering electrodes. ``counts`` holds the spikes of each trial and
    electrode in ``bins`` equal parts of the window.
    """

    trials: pd.DataFrame
    counts: np.ndarray           # trials x electrodes x bins
    channels: tuple[int, ...]

    def of(self, **chosen: str) -> np.ndarray:
        """Rows of the trials with these values, as a mask."""
        mask = np.ones(len(self.trials), dtype=bool)
        for column, value in chosen.items():
            mask &= (self.trials[column] == value).to_numpy()
        return mask

    def by_channel(self, mask: np.ndarray) -> np.ndarray:
        """Mean spikes of every electrode over the chosen trials."""
        if not mask.any():
            return np.full(len(self.channels), np.nan)
        return self.counts[mask].sum(axis=2).mean(axis=0)


def extract(
    recording: Recording, protocol: Protocol, bins: int = 4,
    window_ms: float = WINDOW_MS, blank_ms: float = BLANK_MS,
) -> Responses:
    """
    Count spikes after every stimulus, up to ``window_ms`` after its last pulse.

    Spikes within ``blank_ms`` after any pulse are left out, because the pulse
    itself looks like a spike. ``evoked`` is the number of spikes above what
    the second before the stimulus predicts for the same time.
    """
    channels = tuple(c for c in recording.channel_ids if c in set(USABLE))
    place = np.full(max(recording.channel_ids, default=0) + 1, -1)
    place[list(channels)] = np.arange(len(channels))
    spikes = recording.spikes.sort_values("timestamp_s", kind="stable")
    times = spikes["timestamp_s"].to_numpy(float)
    where = place[spikes["channel"].to_numpy(int)]
    pulses = np.array([p[0] for p in protocol.pulses()])
    if len(pulses) and len(times):
        last = np.searchsorted(pulses, times, side="right") - 1
        since = times - pulses[np.maximum(last, 0)]
        clean = (last < 0) | (since >= blank_ms / 1000)
        times, where = times[clean & (where >= 0)], where[clean & (where >= 0)]

    counts = np.zeros((len(protocol.trials), len(channels), bins), np.int32)
    rows = []
    for n, trial in enumerate(protocol.trials):
        stimulus = protocol.stimuli[trial.stimulus]
        length = (stimulus.length_ms + window_ms) / 1000
        a, b = np.searchsorted(times, [trial.time_s, trial.time_s + length])
        since, who = times[a:b] - trial.time_s, where[a:b]
        part = np.minimum((since / length * bins).astype(int), bins - 1)
        np.add.at(counts[n], (who, part), 1)
        # Time that really counts, without the blanked parts.
        open_s = length - len(stimulus.pulses) * blank_ms / 1000
        early = max(0.0, trial.time_s - BEFORE_S)
        c = np.searchsorted(times, early)
        ahead = trial.time_s - early
        usual = (a - c) / ahead if ahead > 0 else 0.0
        # The first spike of each electrode, then the middle of these.
        first = np.full(len(channels), np.inf)
        np.minimum.at(first, who, since)
        first = first[np.isfinite(first)]
        rows.append((
            n, trial.time_s, trial.stimulus, trial.phase, b - a,
            b - a - usual * open_s, usual / max(1, len(channels)),
            1000 * float(np.median(first)) if len(first) else np.nan,
            len(first),
        ))
    table = pd.DataFrame(rows, columns=[
        "trial", "time_s", "stimulus", "phase", "spikes", "evoked",
        "rate_before_hz", "latency_ms", "answering",
    ])
    return Responses(table, counts, channels)
