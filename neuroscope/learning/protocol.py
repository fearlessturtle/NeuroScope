"""What happens to one culture: phases, and the stimuli in them."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from neuroscope.learning.stimuli import STEP_MS, Stimulus

REST, PROBE, TRAINING = "rest", "probe", "training"
LONGEST_S = 7_200
MOST_TRIALS = 5_000


@dataclass(frozen=True)
class Phase:
    name: str
    start_s: float
    end_s: float
    kind: str

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class Trial:
    time_s: float
    stimulus: str
    phase: str


@dataclass(frozen=True)
class Protocol:
    """Phases follow each other without a gap. Trials are in order of time."""

    group: str
    phases: tuple[Phase, ...]
    trials: tuple[Trial, ...]
    stimuli: dict[str, Stimulus] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.phases[-1].end_s

    def phase(self, name: str) -> Phase:
        return next(p for p in self.phases if p.name == name)

    def pulses(self) -> list[tuple[float, tuple[int, ...], float, int]]:
        """Time, electrodes, current and width of every pulse, in order."""
        found = []
        for trial in self.trials:
            s = self.stimuli[trial.stimulus]
            found += [
                (trial.time_s + offset / 1000, group, s.current_ua, s.pulse_us)
                for offset, group in s.pulses
            ]
        return sorted(found)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            [(n, t.time_s, t.stimulus, t.phase)
             for n, t in enumerate(self.trials)],
            columns=["trial", "time_s", "stimulus", "phase"],
        )

    def check(self) -> "Protocol":
        """Raise a ValueError that names the first problem."""
        if not self.phases:
            raise ValueError("A protocol needs at least one phase.")
        end = 0.0
        for phase in self.phases:
            if abs(phase.start_s - end) > 1e-6 or phase.end_s <= phase.start_s:
                raise ValueError(f"The phase {phase.name} has no valid time.")
            end = phase.end_s
        if len({p.name for p in self.phases}) != len(self.phases):
            raise ValueError("Every phase needs its own name.")
        if self.duration_s > LONGEST_S:
            raise ValueError(
                f"The protocol takes {self.duration_s / 60:.0f} minutes. The "
                f"limit is {LONGEST_S / 60:.0f}. Use fewer or shorter parts."
            )
        if len(self.trials) > MOST_TRIALS:
            raise ValueError(f"Use at most {MOST_TRIALS:,} stimuli.")
        for stimulus in self.stimuli.values():
            stimulus.check()
        phases = {p.name: p for p in self.phases}
        for trial in self.trials:
            if trial.stimulus not in self.stimuli or trial.phase not in phases:
                raise ValueError("A trial names an unknown stimulus or phase.")
            phase = phases[trial.phase]
            last = trial.time_s + self.stimuli[trial.stimulus].length_ms / 1000
            if trial.time_s < phase.start_s or last >= phase.end_s:
                raise ValueError(f"A trial lies outside of {phase.name}.")
        seen: dict[int, float] = {}
        for time, group, _, _ in self.pulses():
            for c in group:
                if time - seen.get(c, -1) < STEP_MS / 1000 - 1e-6:
                    raise ValueError(
                        f"Electrode {c} gets two pulses within {STEP_MS} ms."
                    )
                seen[c] = time
        return self

    def to_json(self) -> str:
        return json.dumps({"neuroscope_protocol": 1, **asdict(self)}, indent=1)

    @classmethod
    def from_json(cls, text: str | bytes) -> "Protocol":
        try:
            data = json.loads(text)
            if data["neuroscope_protocol"] != 1:
                raise ValueError
            found = cls(
                str(data["group"]),
                tuple(Phase(str(p["name"]), float(p["start_s"]),
                            float(p["end_s"]), str(p["kind"]))
                      for p in data["phases"]),
                tuple(Trial(float(t["time_s"]), str(t["stimulus"]),
                            str(t["phase"])) for t in data["trials"]),
                {str(name): Stimulus(
                    str(s["name"]),
                    tuple((int(o), tuple(int(c) for c in g))
                          for o, g in s["pulses"]),
                    float(s["current_ua"]), int(s["pulse_us"]),
                ) for name, s in data["stimuli"].items()},
            )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                "This is not a protocol of the Neural Learning Lab."
            ) from error
        return found.check()


class Timeline:
    """Builds a protocol part by part."""

    def __init__(self, group: str, stimuli: dict[str, Stimulus]) -> None:
        self.group, self.stimuli = group, stimuli
        self.now = 0.0
        self.phases: list[Phase] = []
        self.trials: list[Trial] = []

    def rest(self, name: str, seconds: float) -> "Timeline":
        if seconds > 0:
            self._phase(name, seconds, REST)
        return self

    def block(
        self, name: str, order: Sequence[str | tuple[tuple[str, float], ...]],
        interval_s: float, kind: str = PROBE,
    ) -> "Timeline":
        """
        One entry of ``order`` every ``interval_s``, the first after half of
        it. An entry is a stimulus, or several with a delay in seconds each.
        """
        start = self.now
        for n, entry in enumerate(order):
            at = start + (n + 0.5) * interval_s
            parts = ((entry, 0.0),) if isinstance(entry, str) else entry
            self.trials += [
                Trial(round(at + delay, 3), stimulus, name)
                for stimulus, delay in parts
            ]
        self._phase(name, len(order) * interval_s, kind)
        return self

    def _phase(self, name: str, seconds: float, kind: str) -> None:
        self.phases.append(Phase(name, self.now, self.now + seconds, kind))
        self.now += seconds

    def done(self) -> Protocol:
        self.trials.sort(key=lambda t: t.time_s)
        return Protocol(self.group, tuple(self.phases), tuple(self.trials),
                        self.stimuli).check()


def shuffled(
    names: Sequence[str], times: int, random: np.random.Generator
) -> list[str]:
    """Every name ``times`` times. Each round has all of them, mixed."""
    return [str(n) for _ in range(times) for n in random.permutation(names)]
