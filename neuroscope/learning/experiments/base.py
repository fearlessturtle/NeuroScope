"""What the six experiments have in common."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import Recording
from neuroscope.learning.protocol import Protocol
from neuroscope.learning.responses import Responses

TREATED, CONTROL = "treated", "control"

CHANGED, SAME, UNCLEAR, DESCRIPTIVE = (
    "changed", "no change shown", "unclear", "one group only"
)
LEVEL = 0.05


@dataclass(frozen=True)
class Run:
    """One culture with everything that was recorded from it."""

    group: str
    culture: int
    protocol: Protocol
    recording: Recording
    responses: Responses


@dataclass(frozen=True)
class Findings:
    """
    What an experiment showed.

    ``verdict`` follows from the first row of ``tests`` alone. It was fixed
    before any data existed, so that the best of many results is not chosen.
    """

    verdict: str
    statement: str
    numbers: dict[str, Any]
    tests: pd.DataFrame
    caution: str


@dataclass(frozen=True)
class Experiment:
    """One of the six experiments."""

    key: str
    title: str
    question: str
    hypothesis: str
    control: str
    settings: type
    protocols: Callable[[Any, int], dict[str, Protocol]]
    measure: Callable[[Run, Any], dict[str, pd.DataFrame]]
    conclude: Callable[[dict[str, pd.DataFrame], Any, bool], Findings]
    main_measure: str
    notes: tuple[str, ...] = field(default=())


def option(default: Any, label: str, low: float | None = None,
           high: float | None = None, help: str = "",
           choices: tuple[Any, ...] = ()) -> Any:
    """A setting with what a form and a check need to know about it."""
    return field(default=default, metadata={
        "label": label, "low": low, "high": high, "help": help,
        "choices": choices,
    })


def check_settings(settings: Any) -> Any:
    for f in fields(settings):
        value, about = getattr(settings, f.name), f.metadata
        if about["choices"]:
            if value not in about["choices"]:
                raise ValueError(f"{about['label']}: {value!r} is not a "
                                 "choice.")
        elif not (np.isfinite(value) and about["low"] <= value
                  <= about["high"]):
            raise ValueError(
                f"{about['label']} must be between {about['low']:g} and "
                f"{about['high']:g}."
            )
    return settings


def settings_from(kind: type, data: dict[str, Any]) -> Any:
    """Settings from saved values. Unknown names are refused."""
    known = {f.name: f for f in fields(kind)}
    if set(data) - set(known):
        raise ValueError("The settings belong to another experiment.")
    try:
        found = kind(**{
            name: type(known[name].default)(value)
            for name, value in data.items()
        })
    except (TypeError, ValueError) as error:
        raise ValueError("The settings cannot be read.") from error
    return check_settings(found)


def trial_table(run: Run) -> pd.DataFrame:
    return run.responses.trials.copy()


def per_culture(
    table: pd.DataFrame, value: str, group: str, **chosen: str
) -> pd.Series:
    """Mean of ``value`` for every culture of a group, over chosen rows."""
    part = table[table["group"] == group]
    for column, wanted in chosen.items():
        part = part[part[column] == wanted]
    return part.groupby("culture")[value].mean()


def verdict_of(tests: pd.DataFrame, has_control: bool) -> str:
    """
    From the main comparison: its permutation test and its interval.

    Both must speak for a difference. If only one does, the result is unclear.
    """
    main = tests.iloc[0]
    if not has_control or not np.isfinite(main["p_value"]):
        return DESCRIPTIVE
    signs = (main["p_value"] < LEVEL, main["low"] * main["high"] > 0)
    return CHANGED if all(signs) else UNCLEAR if any(signs) else SAME


def groups_in(table: pd.DataFrame) -> bool:
    return CONTROL in set(table["group"])


def interval(row: pd.Series, unit: str = "", digits: int = 1) -> str:
    """``+3.1 (95% interval 2.0 to 4.2)``"""
    text = f"{row['difference']:+.{digits}f}{unit}"
    if np.isfinite(row["low"]):
        text += (f" (95% interval {row['low']:+.{digits}f} to "
                 f"{row['high']:+.{digits}f})")
    return text


def p_text(p: float) -> str:
    if not np.isfinite(p):
        return "no test possible"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
