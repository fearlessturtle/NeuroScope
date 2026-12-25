"""Pattern recognition: do the responses to patterns become easier to tell apart?"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd

from neuroscope.learning import metrics
from neuroscope.learning.decoding import decode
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
from neuroscope.learning.protocol import (
    PROBE,
    TRAINING,
    Protocol,
    Timeline,
    shuffled,
)
from neuroscope.learning.statistics import compare, test_table
from neuroscope.learning.stimuli import PATTERN_SETS, pattern_set


@dataclass(frozen=True)
class PatternSettings:
    patterns: str = option("Separate corners", "Patterns",
                           choices=tuple(PATTERN_SETS))
    current_ua: float = option(
        0.2, "Current of the tests (uA)", 0.1, 3.0,
        "A weak pulse leaves room for improvement, and changes little by "
        "itself.")
    training_ua: float = option(2.0, "Current of the training (uA)", 0.1, 5.0)
    test_trials: int = option(20, "Test trials for each pattern", 5, 40)
    test_interval_s: float = option(3.0, "Time between test trials (s)", 1, 30)
    rounds: int = option(2, "Training rounds", 1, 6)
    training_trials: int = option(
        50, "Training trials for each pattern and round", 1, 100)
    training_interval_s: float = option(
        2.0, "Time between training trials (s)", 0.5, 30)
    pause_s: float = option(
        60.0, "Pause before each test (s)", 0, 600,
        "Lets tired responses recover, so that they are not mistaken for "
        "learning.")


def test_name(number: int) -> str:
    return f"test {number}"


test_name.__test__ = False


def protocols(s: PatternSettings, seed: int) -> dict[str, Protocol]:
    stimuli = pattern_set(s.patterns, s.current_ua)
    names = list(stimuli)
    strong = {f"{n}, training": replace(p, name=f"{n}, training",
                                        current_ua=s.training_ua)
              for n, p in stimuli.items()}
    found = {}
    for group in (TREATED, CONTROL):
        random = np.random.default_rng([seed, 5])
        line = Timeline(group, {**stimuli, **strong})
        line.block(test_name(0), shuffled(names, s.test_trials, random),
                   s.test_interval_s)
        for n in range(1, s.rounds + 1):
            order = shuffled(names, s.training_trials, random)
            if group == TREATED:
                line.block(f"training {n}", [f"{p}, training" for p in order],
                           s.training_interval_s, TRAINING)
            else:
                line.rest(f"training {n}", len(order) * s.training_interval_s)
            line.rest(f"pause {n}", s.pause_s)
            line.block(test_name(n), shuffled(names, s.test_trials, random),
                       s.test_interval_s, PROBE)
        found[group] = line.done()
    return found


def measure(run: Run, s: PatternSettings) -> dict[str, pd.DataFrame]:
    accuracy, alike, confused, places = [], [], [], []
    trials = run.responses.trials
    for number in range(s.rounds + 1):
        phase = test_name(number)
        mask = run.responses.of(phase=phase)
        if not mask.any():
            continue
        labels = trials.loc[mask, "stimulus"].to_numpy()
        found = decode(run.responses.counts[mask], labels, seed=number)
        spikes = trials.loc[mask, "spikes"].to_numpy()
        accuracy.append({
            "test": number, "accuracy": 100 * found.accuracy,
            "chance": 100 * found.chance, "p_value": found.p_value,
            "variability": np.nanmean([
                metrics.variability(spikes[labels == n]) for n in found.names
            ]),
        })
        means = {
            n: run.responses.by_channel(
                run.responses.of(phase=phase, stimulus=n))
            for n in found.names
        }
        alike += [
            {"test": number, "pair": f"{a} and {b}",
             "similarity": metrics.similarity(means[a], means[b])}
            for a, b in combinations(found.names, 2)
        ]
        confused += [
            {"test": number, "shown": a, "answered": b,
             "percent": 100 * found.confusion[i, j]}
            for i, a in enumerate(found.names)
            for j, b in enumerate(found.names)
        ]
        if number in (0, s.rounds):
            places += [
                {"test": number, "stimulus": n, "electrode": c, "spikes": v}
                for n, values in means.items()
                for c, v in zip(run.responses.channels, values)
            ]
    return {
        "trials": trial_table(run),
        "phases": metrics.phase_table(run.recording, run.protocol),
        "accuracy": pd.DataFrame(accuracy), "similarity": pd.DataFrame(alike),
        "confusion": pd.DataFrame(confused),
        "electrodes": pd.DataFrame(places),
    }


def conclude(tables: dict[str, pd.DataFrame], s: PatternSettings,
             paired: bool) -> Findings:
    table, alike = tables["accuracy"], tables["similarity"]
    last = int(table["test"].max())

    def change(source: pd.DataFrame, value: str, group: str) -> pd.Series:
        return (per_culture(source, value, group, test=last)
                - per_culture(source, value, group, test=0))

    treated = change(table, "accuracy", TREATED)
    has_control = groups_in(table)
    rows = []
    if has_control:
        rows += [
            compare("Change of the accuracy, trained against control",
                    treated, change(table, "accuracy", CONTROL), paired),
            compare("Change of the similarity, trained against control",
                    change(alike, "similarity", TREATED),
                    change(alike, "similarity", CONTROL), paired),
        ]
    chance = float(table["chance"].iloc[0])
    rows += [
        compare("Change of the accuracy, trained", treated),
        compare("Accuracy above chance before training",
                per_culture(table, "accuracy", TREATED, test=0) - chance),
    ]
    tests = test_table(rows)
    before = per_culture(table, "accuracy", TREATED, test=0).mean()
    after = per_culture(table, "accuracy", TREATED, test=last).mean()
    numbers = {
        "Accuracy before": f"{before:.0f}%", "Accuracy after": f"{after:.0f}%",
        "Chance": f"{chance:.0f}%",
    }
    text = (f"The classifier named the right pattern in {before:.0f}% of the "
            f"trials before training and {after:.0f}% after it. Guessing "
            f"gives {chance:.0f}%. ")
    if has_control:
        end = per_culture(table, "accuracy", CONTROL, test=last).mean()
        numbers["Control after"] = f"{end:.0f}%"
        main = tests.iloc[0]
        text += (f"The change beyond the untrained control was "
                 f"{interval(main, ' points')}, {p_text(main['p_corrected'])}.")
    verdict = verdict_of(tests, has_control)
    return Findings(
        verdict, text, numbers, tests,
        "Accuracy above chance only means that the patterns reach different "
        "electrodes. That needs no learning. "
        + ("Only the rise beyond the control is related to training. "
           if verdict == CHANGED else "")
        + "The classifier is outside of the culture, so this does not show "
          "that the network itself recognizes anything.",
    )


PATTERN = Experiment(
    "pattern", "Pattern Recognition",
    "Can neuronal networks develop distinguishable activity patterns in "
    "response to different inputs?",
    "After repeated patterned stimulation, a classifier tells the responses "
    "apart more often than before, and more than in untrained cultures.",
    "The same tests at the same times, with rest in place of the training.",
    PatternSettings, protocols, measure, conclude,
    "Change of the classification accuracy beyond the control",
)
