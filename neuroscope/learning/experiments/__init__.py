"""The six experiments. Reward-based learning runs in ``behavior``."""

from neuroscope.learning.experiments.associative import ASSOCIATIVE
from neuroscope.learning.experiments.base import (
    CHANGED,
    CONTROL,
    DESCRIPTIVE,
    SAME,
    TREATED,
    UNCLEAR,
    Experiment,
    Findings,
    Run,
)
from neuroscope.learning.experiments.habituation import HABITUATION
from neuroscope.learning.experiments.pattern import PATTERN
from neuroscope.learning.experiments.retention import RETENTION
from neuroscope.learning.experiments.synchronization import SYNCHRONIZATION

OPEN_LOOP: dict[str, Experiment] = {
    e.key: e for e in (
        PATTERN, ASSOCIATIVE, HABITUATION, SYNCHRONIZATION, RETENTION,
    )
}

__all__ = [
    "CHANGED", "CONTROL", "DESCRIPTIVE", "OPEN_LOOP", "SAME", "TREATED",
    "UNCLEAR", "Experiment", "Findings", "Run",
]
