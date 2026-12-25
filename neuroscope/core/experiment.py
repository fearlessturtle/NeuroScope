"""
Closed-loop experiments: when these channels fire, stimulate those.

This module holds the plan, the rule that decides when to stimulate, the
control condition, and the comparison of both. It knows no hardware. Runs
happen in ``integrations.cortical_labs``, on simulators only.
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import Recording

PHASES = ("baseline", "stimulation", "recovery")
CLOSED, CONTROL = "closed loop", "control"
PULSE = "stimulation pulse"
FOLLOW_MS = 50.0


@dataclass(frozen=True)
class ModelSettings:
    """How the simulated network behaves. Invented values, not measured."""

    rate_hz: float = 1.0        # spontaneous spikes per second and channel
    response: float = 0.8       # how readily it answers a pulse, 0 to 1
    spread: float = 1.0         # reach of a pulse, in electrode distances


@dataclass(frozen=True)
class ExperimentPlan:
    """
    Stimulate ``stimulate_channels`` when ``trigger_channels`` together have
    fired ``min_spikes`` times within ``window_ms``, at most once every
    ``min_gap_ms``. Only the middle of the three phases has pulses.
    """

    trigger_channels: tuple[int, ...] = (27,)
    min_spikes: int = 1
    window_ms: float = 50.0
    stimulate_channels: tuple[int, ...] = (45,)
    current_ua: float = 1.0
    pulse_us: int = 160
    min_gap_ms: float = 200.0
    baseline_s: float = 20.0
    stimulation_s: float = 40.0
    recovery_s: float = 20.0
    ticks_per_second: int = 100
    seed: int = 1
    model: ModelSettings = field(default_factory=ModelSettings)

    @property
    def duration_s(self) -> float:
        return self.baseline_s + self.stimulation_s + self.recovery_s

    def phases(self) -> dict[str, tuple[float, float]]:
        middle = self.baseline_s + self.stimulation_s
        return {
            "baseline": (0.0, self.baseline_s),
            "stimulation": (self.baseline_s, middle),
            "recovery": (middle, self.duration_s),
        }

    def describe(self) -> str:
        def names(channels: tuple[int, ...]) -> str:
            word = "channel" if len(channels) == 1 else "channels"
            return f"{word} {', '.join(map(str, channels))}"

        times = "once" if self.min_spikes == 1 else f"{self.min_spikes} times"
        return (
            f"When {names(self.trigger_channels)} "
            f"{'has' if len(self.trigger_channels) == 1 else 'together have'} "
            f"fired {times} within "
            f"{self.window_ms:g} ms, send a {self.current_ua:g} uA pulse to "
            f"{names(self.stimulate_channels)}, at most once every "
            f"{self.min_gap_ms:g} ms."
        )

    def to_json(self) -> str:
        return json.dumps({"neuroscope_experiment": 1, **asdict(self)},
                          indent=2)

    @classmethod
    def from_json(cls, text: str | bytes) -> "ExperimentPlan":
        """Read a saved plan. Unknown or badly typed content is refused."""
        try:
            data = json.loads(text)
            if data.pop("neuroscope_experiment") != 1:
                raise ValueError
            model = data.pop("model")
            plan = cls(
                **_typed(cls, data), model=ModelSettings(
                    **_typed(ModelSettings, model)
                ),
            )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                "This is not an experiment plan of NeuroScope."
            ) from error
        return plan


def _typed(kind: type, data: dict[str, Any]) -> dict[str, Any]:
    defaults = {f.name: getattr(kind(), f.name) for f in fields(kind)
                if f.name != "model"}
    if set(data) != set(defaults):
        raise ValueError
    result = {}
    for name, value in data.items():
        default = defaults[name]
        if isinstance(default, tuple):
            result[name] = tuple(int(v) for v in value)
        else:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError
            result[name] = type(default)(number)
    return result


def check_plan(
    plan: ExperimentPlan, channel_count: int, not_stimulable: Iterable[int],
    max_current_ua: float, max_charge_nc: float, pulse_step_us: int,
) -> None:
    """Raise a ValueError that names the first problem of a plan."""
    blocked = set(not_stimulable)
    for name, channels in (("trigger", plan.trigger_channels),
                           ("stimulation", plan.stimulate_channels)):
        if not channels:
            raise ValueError(f"Choose at least one {name} channel.")
        if len(set(channels)) != len(channels):
            raise ValueError(f"A {name} channel is listed twice.")
        if not all(0 <= c < channel_count for c in channels):
            raise ValueError(f"Channels go from 0 to {channel_count - 1}.")
        wrong = sorted(blocked & set(channels))
        if wrong:
            raise ValueError(
                f"Channels {wrong} are ground or reference electrodes. They "
                "cannot be used."
            )
    if set(plan.trigger_channels) & set(plan.stimulate_channels):
        raise ValueError(
            "A channel cannot trigger its own stimulation, because the pulse "
            "itself looks like a spike there."
        )
    if not 0 < plan.current_ua <= max_current_ua:
        raise ValueError(f"The current must be above 0 and up to "
                         f"{max_current_ua:g} uA.")
    if plan.pulse_us <= 0 or plan.pulse_us % pulse_step_us:
        raise ValueError(f"The pulse width must be a multiple of "
                         f"{pulse_step_us} us.")
    charge = plan.current_ua * plan.pulse_us / 1000
    if charge > max_charge_nc:
        raise ValueError(f"The pulse carries {charge:.2f} nC. The limit is "
                         f"{max_charge_nc:g} nC.")
    if not 1 <= plan.min_spikes <= 50 or not 1 <= plan.window_ms <= 1000:
        raise ValueError("Use 1 to 50 spikes and a window of 1 to 1000 ms.")
    if not 20 <= plan.min_gap_ms <= 60_000:
        raise ValueError("Leave at least 20 ms between pulses.")
    if not 20 <= plan.ticks_per_second <= 250:
        raise ValueError("Use 20 to 250 decisions per second.")
    if plan.baseline_s < 5 or plan.stimulation_s < 5 or plan.recovery_s < 0:
        raise ValueError("Baseline and stimulation need at least 5 s each.")
    if plan.duration_s > 600:
        raise ValueError("An experiment can last up to 10 minutes.")
    if plan.seed < 0:
        raise ValueError("The seed must not be negative.")
    model = plan.model
    if not (0 < model.rate_hz <= 20 and 0 <= model.response <= 1
            and 0.2 <= model.spread <= 4):
        raise ValueError("The settings of the simulated network are out of "
                         "range.")


class Rule:
    """
    Decides at the end of every tick whether to stimulate now.

    A spike counts towards one pulse only, so a pulse always needs new
    spikes.
    """

    def __init__(self, plan: ExperimentPlan) -> None:
        self.plan = plan
        self._recent: deque[float] = deque()
        self._last = -math.inf

    def update(self, now_s: float, spikes: Iterable[tuple[float, int]]) -> bool:
        plan = self.plan
        self._recent.extend(
            t for t, channel in spikes if channel in plan.trigger_channels
        )
        oldest = now_s - plan.window_ms / 1000
        while self._recent and self._recent[0] < oldest:
            self._recent.popleft()
        first, last = plan.phases()["stimulation"]
        if not first <= now_s < last:
            return False
        if len(self._recent) < plan.min_spikes:
            return False
        if now_s - self._last < plan.min_gap_ms / 1000 - 1e-9:
            return False
        self._recent.clear()
        self._last = now_s
        return True


class Schedule:
    """Pulses at given times, whatever the network does. The control."""

    def __init__(self, times_s: Iterable[float]) -> None:
        self._due = deque(sorted(times_s))

    def update(self, now_s: float, spikes: Iterable[tuple[float, int]]) -> bool:
        if not self._due or self._due[0] > now_s:
            return False
        self._due.popleft()
        return True


def control_times(plan: ExperimentPlan, pulses: int) -> np.ndarray:
    """As many pulses as the closed loop had, at random times."""
    if pulses < 1:
        raise ValueError(
            "The rule never fired, so there was no stimulation. Ask for "
            "fewer spikes, a longer window, or a more active trigger channel."
        )
    first, last = plan.phases()["stimulation"]
    gap = plan.min_gap_ms / 1000 + 1 / plan.ticks_per_second
    room = max(0.0, last - first - 1 / plan.ticks_per_second
               - (pulses - 1) * gap)
    # Drawing in the free time and then adding the gaps keeps every distance.
    random = np.random.default_rng([plan.seed, 99])
    return (first + np.sort(random.uniform(0, room, pulses))
            + gap * np.arange(pulses))


def pulse_times(recording: Recording) -> np.ndarray:
    events = recording.events
    if events is None or events.empty:
        return np.empty(0)
    chosen = events[events["event"] == PULSE]
    return np.unique(chosen["timestamp_s"].to_numpy(dtype=float))


def _follows(first: np.ndarray, second: np.ndarray, window_s: float) -> float:
    """Share of ``first`` that has a ``second`` soon after it."""
    if len(first) == 0:
        return math.nan
    second = np.sort(second)
    low = np.searchsorted(second, first, side="right")
    high = np.searchsorted(second, first + window_s, side="right")
    return float(np.mean(high > low))


def phase_results(
    plan: ExperimentPlan, recording: Recording, condition: str
) -> pd.DataFrame:
    """Rates and the trigger-to-target link in every phase of one run."""
    times = recording.spikes["timestamp_s"].to_numpy()
    channels = recording.spikes["channel"].to_numpy()
    pulses = pulse_times(recording)
    others = [c for c in recording.channel_ids
              if c not in plan.trigger_channels + plan.stimulate_channels]
    rows = []
    for phase, (first, last) in plan.phases().items():
        if last <= first:
            continue
        inside = (times >= first) & (times < last)

        def rate(group: Iterable[int]) -> float:
            group = list(group)
            hits = inside & np.isin(channels, group)
            return float(hits.sum() / (last - first) / max(1, len(group)))

        trigger = times[inside & np.isin(channels, plan.trigger_channels)]
        target = times[np.isin(channels, plan.stimulate_channels)]
        rows.append({
            "condition": condition, "phase": phase,
            "pulses": int(((pulses >= first) & (pulses < last)).sum()),
            "trigger_hz": rate(plan.trigger_channels),
            "target_hz": rate(plan.stimulate_channels),
            "other_hz": rate(others),
            "followed_percent": 100 * _follows(
                trigger, target, FOLLOW_MS / 1000
            ),
        })
    return pd.DataFrame(rows)


def channel_change(
    plan: ExperimentPlan, recording: Recording
) -> pd.DataFrame:
    """Rate of every channel in baseline and stimulation."""
    phases = plan.phases()
    result = pd.DataFrame({"channel": recording.channel_ids})
    for phase in ("baseline", "stimulation"):
        first, last = phases[phase]
        spikes = recording.spikes[
            recording.spikes["timestamp_s"].between(first, last, "left")
        ]
        counts = spikes.groupby("channel").size()
        result[f"{phase}_hz"] = (
            result["channel"].map(counts).fillna(0) / (last - first)
        )
    result["change_hz"] = result["stimulation_hz"] - result["baseline_hz"]
    return result


def over_repeats(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Median and range over runs with different seeds."""
    table = pd.concat(tables, ignore_index=True)
    values = [c for c in table.columns if c not in ("condition", "phase")]
    grouped = table.groupby(["condition", "phase"], sort=False)[values]
    return pd.concat({
        "median": grouped.median(), "lowest": grouped.min(),
        "highest": grouped.max(),
    }, axis=1)
