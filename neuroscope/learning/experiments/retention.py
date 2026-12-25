"""Memory and retention: is a change still there after a rest?"""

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
    ratio_interval,
    test_table,
)
from neuroscope.learning.stimuli import sequence, together

ELECTRODES = (18, 27, 36, 45)
BASELINE, TRAIN, SETTLE, IMMEDIATE, REST_, DELAYED = (
    "baseline", "training", "settle", "immediate", "rest", "delayed"
)


@dataclass(frozen=True)
class RetentionSettings:
    current_ua: float = option(1.0, "Current (uA)", 0.1, 5.0)
    tests: int = option(15, "Test pulses each time", 3, 60)
    test_interval_s: float = option(6.0, "Time between test pulses (s)", 1, 60)
    trains: int = option(40, "Training trains", 1, 400)
    train_interval_s: float = option(3.0, "Time between trains (s)", 0.5, 60)
    settle_s: float = option(
        90.0, "Pause before the first test (s)", 0, 600,
        "Training also tires the paths. Without a pause, that hides what "
        "was gained.")
    rest_s: float = option(600.0, "Rest before the delayed test (s)", 30, 3600)


def protocols(s: RetentionSettings, seed: int) -> dict[str, Protocol]:
    stimuli = {
        "test": together("test", ELECTRODES, s.current_ua),
        "train": sequence("train", ELECTRODES, s.current_ua, 10),
    }
    found = {}
    for group in (TREATED, CONTROL):
        line = Timeline(group, stimuli)
        line.block(BASELINE, ["test"] * s.tests, s.test_interval_s)
        if group == TREATED:
            line.block(TRAIN, ["train"] * s.trains, s.train_interval_s,
                       TRAINING)
        else:
            line.rest(TRAIN, s.trains * s.train_interval_s)
        line.rest(SETTLE, s.settle_s)
        line.block(IMMEDIATE, ["test"] * s.tests, s.test_interval_s)
        line.rest(REST_, s.rest_s)
        line.block(DELAYED, ["test"] * s.tests, s.test_interval_s, PROBE)
        found[group] = line.done()
    return found


def measure(run: Run, s: RetentionSettings) -> dict[str, pd.DataFrame]:
    r = run.responses
    base = r.by_channel(r.of(phase=BASELINE))
    rows, places = [], []
    for phase in (BASELINE, IMMEDIATE, DELAYED):
        mask = r.of(phase=phase)
        part, mean = r.trials[mask], r.by_channel(mask)
        rows.append({
            "phase": phase, "evoked": part["evoked"].mean(),
            "latency_ms": part["latency_ms"].mean(),
            "variability": metrics.variability(part["spikes"]),
            "similarity_to_baseline": metrics.similarity(mean, base),
        })
        places += [{"phase": phase, "electrode": c, "spikes": v}
                   for c, v in zip(r.channels, mean)]
    return {
        "trials": trial_table(run),
        "phases": metrics.phase_table(run.recording, run.protocol),
        "responses": pd.DataFrame(rows), "electrodes": pd.DataFrame(places),
    }


def conclude(tables: dict[str, pd.DataFrame], s: RetentionSettings,
             paired: bool) -> Findings:
    table = tables["responses"]

    def change(group: str, phase: str) -> pd.Series:
        return (per_culture(table, "evoked", group, phase=phase)
                - per_culture(table, "evoked", group, phase=BASELINE))

    now, later = change(TREATED, IMMEDIATE), change(TREATED, DELAYED)
    has_control = groups_in(table)
    rows = []
    kept = (np.nan,) * 3
    if has_control:
        now_c, later_c = change(CONTROL, IMMEDIATE), change(CONTROL, DELAYED)
        rows += [
            compare("Delayed change, trained against control",
                    later, later_c, paired),
            compare("Immediate change, trained against control",
                    now, now_c, paired),
        ]
        # Without twins, the mean of the control group is taken off.
        first = now - now_c if paired else now - now_c.mean()
        second = later - later_c if paired else later - later_c.mean()
        kept = ratio_interval(second.to_numpy(), first.to_numpy())
    rows += [
        compare("Delayed against immediate, trained", later, now),
        compare("Immediate change, trained", now),
    ]
    tests = test_table(rows)
    level = [per_culture(table, "evoked", TREATED, phase=p).mean()
             for p in (BASELINE, IMMEDIATE, DELAYED)]
    text = (f"The test pulse evoked {level[0]:.1f} spikes before training, "
            f"{level[1]:.1f} after it, and {level[2]:.1f} after "
            f"{s.rest_s / 60:g} minutes of rest. ")
    numbers = dict(zip(("Baseline", "Immediate", "Delayed"),
                       (f"{v:.1f} spikes" for v in level)))
    if has_control:
        main = tests.iloc[0]
        text += (f"After the rest, the change beyond the control was "
                 f"{interval(main, ' spikes')}, {p_text(main['p_corrected'])}.")
        if np.isfinite(kept[0]):
            numbers["Retention"] = f"{100 * kept[0]:.0f}%"
            text += (f" That is {100 * kept[0]:.0f}% of the immediate change "
                     f"(95% interval {100 * kept[1]:.0f} to "
                     f"{100 * kept[2]:.0f}%).")
        else:
            numbers["Retention"] = "Not available"
            text += (" There was no clear immediate change, so a share of it "
                     "cannot be given.")
    verdict = verdict_of(tests, has_control)
    return Findings(
        verdict, text, numbers, tests,
        (f"The change outlasted the stimulation by {s.rest_s / 60:g} minutes. "
         if verdict == CHANGED else "")
        + "Persistence over minutes is not long-term memory. That would need "
          "tests over hours and days, a change that is specific to what was "
          "trained, and evidence from the synapses themselves.",
    )


RETENTION = Experiment(
    "retention", "Memory & Retention",
    "Do neuronal response changes persist after stimulation ends?",
    "Training trains make the response to a test pulse stronger, and part of "
    "that is still there after a rest, beyond what untrained cultures show.",
    "The same tests at the same times, with rest in place of the training.",
    RetentionSettings, protocols, measure, conclude,
    "Change of the response after the rest, beyond the control",
)
