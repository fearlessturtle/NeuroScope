"""
The opening of Beethoven's piano sonata op. 27 no. 2, as data.

Twelve bars of twelve steps. The last three lead back to the first bar
and are not Beethoven's. Notes that fall between two steps are moved to
the earlier one.
"""

from __future__ import annotations

from functools import cache

import numpy as np

BEAT_S = 60 / 55
STEP_S = BEAT_S / 3
BAR = 12                    # steps in a bar
REST = 0                    # "no new note" in the bass and the tune

# bass notes with their length in beats | triplets | tune: note, beat, beats
_BARS = (
    ("C#2 C#3:4", "G#3 C#4 E4,G#3 C#4 E4,G#3 C#4 E4,G#3 C#4 E4", ""),
    ("B1 B2:4", "G#3 C#4 E4,G#3 C#4 E4,G#3 C#4 E4,G#3 C#4 E4", ""),
    ("A1 A2:2 F#1 F#2:2", "A3 C#4 E4,A3 C#4 E4,A3 D4 F#4,A3 D4 F#4", ""),
    ("G#1 G#2:2 G#1 G#2:2",
     "G#3 C4 F#4,G#3 C#4 E4,G#3 C#4 D#4,F#3 C4 D#4", ""),
    ("C#2 G#2 C#3:4", "E3 G#3 C#4,G#3 C#4 E4,G#3 C#4 E4,G#3 C#4 E4",
     "G#4 3 .75,G#4 3.75 .25"),
    ("C2 G#2 C3:4", "G#3 D#4 F#4,G#3 D#4 F#4,G#3 D#4 F#4,G#3 D#4 F#4",
     "G#4 0 3,G#4 3 .75,G#4 3.75 .25"),
    ("C#2 C#3:2 F#1 F#2:2", "G#3 C#4 E4,G#3 C#4 E4,A3 C#4 F#4,A3 C#4 F#4",
     "G#4 0 2,A4 2 2"),
    ("B1 B2:2 B1 B2:2", "G#3 B3 E4,G#3 B3 E4,A3 B3 D#4,A3 B3 D#4",
     "G#4 0 2,F#4 2 1,B4 3 1"),
    ("E2 E3:4", "G#3 B3 E4,G#3 B3 E4,G#3 B3 E4,G#3 B3 E4", "E4 0 2"),
    ("A1 A2:2 F#1 F#2:2", "A3 C#4 E4,A3 C#4 E4,A3 C#4 F#4,A3 C#4 F#4",
     "A4 2 2"),
    ("G#1 G#2:4", "G#3 C#4 E4,G#3 C#4 E4,F#3 C4 D#4,F#3 C4 D#4",
     "G#4 0 2,F#4 2 2"),
    ("C#2 C#3:4", "G#3 C#4 E4,G#3 C#4 E4,G#3 C#4 E4,G#3 C#4 E4", "E4 0 3"),
)
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def number(name: str) -> int:
    """MIDI number of a note, such as 61 for C#4."""
    return _NAMES.index(name[:-1]) + 12 * (int(name[-1]) + 1)


def name(note: int) -> str:
    return f"{_NAMES[note % 12]}{note // 12 - 1}"


@cache
def right_hand() -> tuple[int, ...]:
    """The triplets, one note for every step."""
    return tuple(number(n) for _, triplets, _ in _BARS
                 for n in triplets.replace(",", " ").split())


@cache
def bass() -> tuple[tuple[int, ...], ...]:
    """The left hand. An empty chord means that the last one sounds on."""
    steps: list[tuple[int, ...]] = []
    for text, _, _ in _BARS:
        bar: list[tuple[int, ...]] = [()] * BAR
        at, notes = 0, []
        for word in text.split():
            note, _, beats = word.partition(":")
            notes.append(number(note))
            if beats:
                bar[at] = tuple(notes)
                at, notes = at + 3 * int(beats), []
        steps += bar
    return tuple(steps)


@cache
def tune() -> tuple[int, ...]:
    """The melody above. ``REST`` means no new note."""
    steps = np.full(BAR * len(_BARS), REST)
    for place, (_, _, text) in enumerate(_BARS):
        for part in text.split(",") if text else ():
            note, beat, _ = part.split()
            steps[place * BAR + int(float(beat) * 3)] = number(note)
    return tuple(steps.tolist())
