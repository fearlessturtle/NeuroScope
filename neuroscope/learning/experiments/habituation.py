"""Habituation: do responses fall with repetition, and do they come back?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroscope.learning import metrics
from neuroscope.learning.experiments.base import (
    CHANGED,
    CONTROL,
    TREATED,
    Experiment,
    Findings,
    Run,
    groups_in,
    interval,
    option,
    p_text,
    per_culture,
    trial_table,
    verdict_of,
)
from neuroscope.learning.protocol import PROBE, TRAINING, Protocol, Timeline
from neuroscope.learning.statistics import (
    compare,
    percent_change,
    test_table,
)
from neuroscope.learning.stimuli import SITE_A, SITE_B, together

BASELINE, SERIES, TEST, REST_, RECOVERY = (
    "baseline", "series", "test", "rest", "recovery"
)


@dataclass(frozen=True)
class HabituationSettings:
    current_ua: float = option(1.0, "Current (uA)", 0.1, 5.0)
    baseline_trials: int = option(
        10, "Baseline trials of each stimulus", 3, 60)
    slow_interval_s: float = option(
        10.0, "Time between baseline trials (s)", 2, 60)
    repeats: int = option(60, "Repeated stimuli", 5, 500)
    fast_interval_s: float = option(
        2.0, "Time between repeated stimuli (s)", 0.5, 30)
    test_trials: int = option(
        4, "Tests of each stimulus right after the series", 2, 20)
    rest_s: float = option(120.0, "Rest before the recovery test (s)", 0, 1800)


def protocols(s: HabituationSettings, seed: int) -> dict[str, Protocol]:
    # A is repeated. B is not, and shows whether everything got weaker.
    stimuli = {"A": together("A", SITE_A, s.current_ua),
               "B": together("B", SITE_B, s.current_ua)}
    found = {}
    for group in (TREATED, CONTROL):
        line = Timeline(group, stimuli)
        line.block(BASELINE, ["A", "B"] * s.baseline_trials,
                   s.slow_interval_s)
        if group == TREATED:
            line.block(SERIES, ["A"] * s.repeats, s.fast_interval_s, TRAINING)
        else:
            line.rest(SERIES, s.repeats * s.fast_interval_s)
        line.block(TEST, ["A", "B"] * s.test_trials, s.fast_interval_s / 2)
        line.rest(REST_, s.rest_s)
        line.block(RECOVERY, ["A", "B"] * s.baseline_trials,
                   s.slow_interval_s, PROBE)
        found[group] = line.done()
    return found


def measure(run: Run, s: HabituationSettings) -> dict[str, pd.DataFrame]:
    trials = trial_table(run)
    usual = trials[trials["phase"] == BASELINE].groupby("stimulus")[
        "evoked"].mean()
    trials["percent_of_baseline"] = 100 + percent_change(
        trials["evoked"], trials["stimulus"].map(usual)
    )
    trials["repeat"] = trials.groupby(["phase", "stimulus"]).cumcount() + 1
    parts = trials.groupby(["phase", "stimulus"], sort=False)
    table = parts[["evoked", "latency_ms", "percent_of_baseline",
                   "answering"]].mean().reset_index()
    table["variability"] = parts["spikes"].apply(
        metrics.variability).to_numpy()
    return {
        "trials": trials,
        "phases": metrics.phase_table(run.recording, run.protocol),
        "responses": table,
    }


def conclude(tables: dict[str, pd.DataFrame], s: HabituationSettings,
             paired: bool) -> Findings:
    table = tables["responses"]

    def level(group: str, phase: str, stimulus: str) -> pd.Series:
        return per_culture(table, "percent_of_baseline", group, phase=phase,
                           stimulus=stimulus)

    has_control = groups_in(table)
    after, other = level(TREATED, TEST, "A"), level(TREATED, TEST, "B")
    back = level(TREATED, RECOVERY, "A")
    rows = []
    if has_control:
        rows.append(compare(
            "Response to A after the series, repeated against control",
            after, level(CONTROL, TEST, "A"), paired))
    rows += [
        compare("After the series, repeated A against other stimulus B",
                after, other),
        compare("Response to A, after the rest against after the series",
                back, after),
        compare("Response to A after the rest against baseline", back - 100),
    ]
    tests = test_table(rows)
    numbers = {
        "A after the series": f"{after.mean():.0f}% of baseline",
        "B after the series": f"{other.mean():.0f}% of baseline",
        "A after the rest": f"{back.mean():.0f}% of baseline",
    }
    text = (
        f"After {s.repeats} repeats the response to A was {after.mean():.0f}% "
        f"of its baseline. The response to B, which was not repeated, was "
        f"{other.mean():.0f}%. After {s.rest_s:g} s of rest A was back at "
        f"{back.mean():.0f}%. "
    )
    if has_control:
        numbers["Control A at that time"] = (
            f"{level(CONTROL, TEST, 'A').mean():.0f}% of baseline")
        main = tests.iloc[0]
        text += ("The change beyond the control was "
                 f"{interval(main, ' points', 0)}, "
                 f"{p_text(main['p_corrected'])}.")
    verdict = verdict_of(tests, has_control)
    named = {r["comparison"].split(",")[0]: r for _, r in tests.iterrows()}
    special = named["After the series"]["p_corrected"] < 0.05
    caution = (
        "A falling response has several possible causes: habituation, tired "
        "synapses, adapted cells, or electrodes and cells that suffer from "
        "the pulses. "
    )
    if verdict == CHANGED and special:
        caution += ("Here B kept more of its response than A, which speaks "
                    "against a general loss. ")
    elif verdict == CHANGED:
        caution += ("Here B did not clearly keep more of its response than A, "
                    "so a general loss remains possible. ")
    return Findings(
        verdict, text, numbers, tests,
        caution + "Habituation is defined for behaviour. In a culture, "
        "response depression or adaptation is the safer word.",
    )


HABITUATION = Experiment(
    "habituation", "Habituation",
    "Do neuronal responses decrease during repeated stimulation, and can they "
    "recover after stimulation stops?",
    "The response to a repeated stimulus falls below its baseline, the "
    "response to another stimulus falls less, and rest brings the first one "
    "back.",
    "The same tests at the same times, with rest in place of the series.",
    HabituationSettings, protocols, measure, conclude,
    "Response to the repeated stimulus after the series, beyond the control",
)
