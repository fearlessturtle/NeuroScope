"""
A recording chooses the keys, and every performance as sound.

The recording was made without any piano. The sonata gives the harmony,
and the activity of the electrodes only decides which of its three notes
is played, or that nothing is. So this is a way to listen to a recording,
not music that the cells made.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroscope.core.recording import Recording
from neuroscope.learning.piano import score

RATE = 22_050
PARTIALS = ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1), (5, 0.05))
QUIET_S = 1.0       # a silence of this length counts as sleep
Note = tuple[float, float, int, str]


@dataclass(frozen=True)
class Performance:
    notes: list[Note]                      # start, length, MIDI number, part
    asleep: list[tuple[float, float]]      # silences, in seconds
    duration_s: float


def play_recording(recording: Recording, start_s: float = 0.0,
                   length_s: float = 60.0) -> Performance:
    """The electrodes are dealt into three groups of about equal activity.

    In every step, the group furthest above its own mean plays its note.
    """
    spikes = recording.spikes
    if spikes is None or not len(spikes):
        raise ValueError("This recording has no spikes. Detect them under "
                         "Spike Analysis first.")
    if not 1 <= length_s <= 600:
        raise ValueError("Play 1 to 600 seconds.")
    times = spikes["timestamp_s"].to_numpy(float) - start_s
    inside = (times >= 0) & (times < length_s)
    if not inside.any():
        raise ValueError("There are no spikes in this part.")
    times, channels = times[inside], spikes["channel"].to_numpy()[inside]
    names, order = np.unique(channels, return_inverse=True)
    if len(names) < 3:
        raise ValueError("At least three active electrodes are needed.")
    busy = np.argsort(-np.bincount(order), kind="stable")
    group = np.empty(len(names), int)
    # 0 1 2 2 1 0 0 1 2 ...
    group[busy] = np.resize([0, 1, 2, 2, 1, 0], len(names))
    length_s = min(length_s, float(times.max()) + score.STEP_S)
    steps = int(np.ceil(length_s / score.STEP_S))
    counts = np.zeros((steps, 3))
    np.add.at(counts, (np.minimum((times / score.STEP_S).astype(int),
                                  steps - 1), group[order]), 1)
    above = (counts - counts.mean(0)) / np.sqrt(counts.mean(0) + 1e-9)
    piece = score.right_hand()
    notes: list[Note] = []
    for t in np.flatnonzero(counts.sum(1)):
        first = t % len(piece) // 3 * 3
        choice = int(np.where(counts[t] > 0, above[t], -np.inf).argmax())
        notes.append((float(t * score.STEP_S), score.STEP_S,
                      piece[first + choice], "hand"))
    edges = np.concatenate([[0.0], np.sort(times), [length_s]])
    gaps = np.diff(edges)
    asleep = [(float(edges[i]), float(edges[i + 1]))
              for i in np.flatnonzero(gaps >= QUIET_S)]
    return Performance(notes, asleep, length_s)


def sound(notes: list[Note], rate: int = RATE) -> np.ndarray:
    """A plain struck string for every note, between -1 and 1."""
    if not notes:
        return np.zeros(rate, dtype=np.float32)
    ring = 1.6
    out = np.zeros(int((max(n[0] for n in notes) + ring + 0.1) * rate) + 1)
    t = np.arange(int(ring * rate)) / rate
    made: dict[int, np.ndarray] = {}
    for start, _, note, part in notes:
        if note not in made:
            hz = 440 * 2 ** ((note - 69) / 12)
            made[note] = sum(
                size * np.sin(2 * np.pi * hz * n * t) * np.exp(-t * (1.6 + n))
                for n, size in PARTIALS
            ) * np.minimum(1, t / 0.004) * np.minimum(1, (ring - t) / 0.05)
        at = int(start * rate)
        out[at:at + len(t)] += made[note] * (0.6 if part == "hand" else 1.0)
    return (out / max(1e-9, np.abs(out).max()) * 0.9).astype(np.float32)
