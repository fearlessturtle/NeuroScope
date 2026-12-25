"""Associative learning: does pairing two stimuli change the response to one?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from neuroscope.learning import metrics
from neuroscope.learning.experiments.base import (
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
from neuroscope.learning.stimuli import SITE_A, SITE_B, together

BEFORE, PAIRING, PAUSE, AFTER = "before", "pairing", "pause", "after"
TERRITORY = 12        # electrodes that count as belonging to B


@dataclass(frozen=True)
class AssociativeSettings:
    current_ua: float = option(1.0, "Current (uA)", 0.1, 5.0)
    tests: int = option(12, "Tests of each stimulus, before and after", 3, 60)
    test_interval_s: float = option(8.0, "Time between tests (s)", 1, 60)
    pairs: int = option(60, "Pairings", 1, 400)
    pair_interval_s: float = option(5.0, "Time between pairings (s)", 1, 60)
    delay_ms: int = option(
        30, "B follows A after (ms)", 10, 100,
        "The simulated culture links stimuli up to 100 ms apart.")
    pause_s: float = option(
        90.0, "Pause before the second test (s)", 0, 1800,
        "Lets tired responses recover.")


def protocols(s: AssociativeSettings, seed: int) -> dict[str, Protocol]:
    stimuli = {"A": together("A", SITE_A, s.current_ua),
               "B": together("B", SITE_B, s.current_ua)}
    delay = round(s.delay_ms / 10) / 100
    # Unpaired: as many of both, as far apart as possible.
    gaps = {TREATED: delay, CONTROL: s.pair_interval_s / 2}
    found = {}
    for group, gap in gaps.items():
        random = np.random.default_rng([seed, 5])
        line = Timeline(group, stimuli)
        line.block(BEFORE, shuffled(["A", "B"], s.tests, random), s.test_interval_s)
        pair = (("A", -gap / 2 if group == CONTROL else 0.0),
                ("B", gap / 2 if group == CONTROL else gap))
        line.block(PAIRING, [pair] * s.pairs, s.pair_interval_s, TRAINING)
        line.rest(PAUSE, s.pause_s)
        line.block(AFTER, shuffled(["A", "B"], s.tests, random), s.test_interval_s,
                   PROBE)
        found[group] = line.done()
    return found


def measure(run: Run, s: AssociativeSettings) -> dict[str, pd.DataFrame]:
    r = run.responses
    means = {
        (phase, name): r.by_channel(r.of(phase=phase, stimulus=name))
        for phase in (BEFORE, AFTER) for name in "AB"
    }
    # Electrodes that answer B much more than A before any pairing.
    lead = means[BEFORE, "B"] - means[BEFORE, "A"]
    territory = np.argsort(-np.nan_to_num(lead, nan=-np.inf))[:TERRITORY]
    rows = []
    for phase in (BEFORE, AFTER):
        chosen = r.of(phase=phase, stimulus="A")
        trials = r.trials[chosen]
        rows.append({
            "phase": phase,
            "a_in_b": float(r.counts[chosen][:, territory].sum((1, 2)).mean()),
            "a_evoked": trials["evoked"].mean(),
            "b_evoked": r.trials.loc[
                r.of(phase=phase, stimulus="B"), "evoked"].mean(),
            "a_latency_ms": trials["latency_ms"].mean(),
            "similarity": metrics.similarity(means[phase, "A"],
                                             means[phase, "B"]),
            "a_variability": metrics.variability(trials["spikes"]),
        })
    # Each A of the pairing: spikes in the electrodes of B before B comes.
    # It is the only moment in the training when A can be seen alone.
    during = []
    times = run.recording.spikes["timestamp_s"].to_numpy()
    where = run.recording.spikes["channel"].to_numpy()
    mine = np.isin(where, np.array(r.channels)[territory])
    own = np.sort(times[mine])
    window = min(s.delay_ms, 30) / 1000
    firsts = r.trials.loc[r.of(phase=PAIRING, stimulus="A"), "time_s"]
    for number, time in enumerate(firsts, 1):
        low, high = np.searchsorted(own, [time + 0.003, time + window])
        during.append({"pairing": number, "a_in_b_early": high - low})
    history = pd.DataFrame(during)
    link = np.nan
    if len(history) > 2 and history["a_in_b_early"].nunique() > 1:
        link = stats.spearmanr(history["pairing"], history["a_in_b_early"])[0]
    electrodes = pd.DataFrame([
        {"phase": phase, "stimulus": name, "electrode": c, "spikes": v,
         "territory": n in territory}
        for (phase, name), values in means.items()
        for n, (c, v) in enumerate(zip(r.channels, values))
    ])
    return {
        "trials": trial_table(run),
        "phases": metrics.phase_table(run.recording, run.protocol),
        "responses": pd.DataFrame(rows), "pairings": history,
        "history": pd.DataFrame([{"rank_correlation": link}]),
        "electrodes": electrodes,
    }


def conclude(tables: dict[str, pd.DataFrame], s: AssociativeSettings,
             paired: bool) -> Findings:
    table = tables["responses"]

    def change(value: str, group: str) -> pd.Series:
        return (per_culture(table, value, group, phase=AFTER)
                - per_culture(table, value, group, phase=BEFORE))

    has_control = groups_in(table)
    rows = []
    if has_control:
        rows += [
            compare("Change of A in the electrodes of B, paired against "
                    "unpaired", change("a_in_b", TREATED),
                    change("a_in_b", CONTROL), paired),
            compare("Change of the similarity of A and B, paired against "
                    "unpaired", change("similarity", TREATED),
                    change("similarity", CONTROL), paired),
            compare("Change of the response to B, paired against unpaired",
                    change("b_evoked", TREATED), change("b_evoked", CONTROL),
                    paired),
        ]
    rows += [
        compare("Change of A in the electrodes of B, paired",
                change("a_in_b", TREATED)),
        compare("Rank correlation of pairing number and early response",
                per_culture(tables["history"], "rank_correlation", TREATED)),
    ]
    tests = test_table(rows)
    before = per_culture(table, "a_in_b", TREATED, phase=BEFORE).mean()
    after = per_culture(table, "a_in_b", TREATED, phase=AFTER).mean()
    numbers = {"A at site B, before": f"{before:.1f} spikes",
               "After pairing": f"{after:.1f} spikes"}
    text = (f"Stimulus A alone evoked {before:.1f} spikes in the electrodes "
            f"that belong to B before the pairing and {after:.1f} after it. ")
    if has_control:
        end = per_culture(table, "a_in_b", CONTROL, phase=AFTER).mean()
        numbers["After unpaired stimuli"] = f"{end:.1f} spikes"
        main = tests.iloc[0]
        text += ("The change beyond the unpaired control was "
                 f"{interval(main, ' spikes')}, {p_text(main['p_corrected'])}.")
    numbers["Similarity of A and B"] = round(float(
        per_culture(table, "similarity", TREATED, phase=AFTER).mean()), 2)
    return Findings(
        verdict_of(tests, has_control), text, numbers, tests,
        "A stronger response or a higher correlation is an observation, not "
        "proof of associative learning. Stimulation alone can raise both, "
        "which is why the control gets as many pulses, only never close "
        "together. The order of A and B, and whether the change lasts, need "
        "their own experiments.",
    )


ASSOCIATIVE = Experiment(
    "associative", "Associative Learning",
    "Does repeated pairing of stimuli produce measurable changes in neuronal "
    "responses?",
    "After A and B were paired, A alone evokes more spikes in the electrodes "
    "that answer B, and more than after as many unpaired stimuli.",
    "As many stimuli A and B, but never close together in time.",
    AssociativeSettings, protocols, measure, conclude,
    "Change of the response to A in the electrodes of B, beyond the control",
)
