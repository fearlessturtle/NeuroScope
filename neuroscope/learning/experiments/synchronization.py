"""Synchronization: does stimulation change how electrodes fire together?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroscope.core.network_analysis import channel_correlation_matrix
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
from neuroscope.learning.protocol import TRAINING, Protocol, Timeline, shuffled
from neuroscope.learning.statistics import compare, test_table
from neuroscope.learning.stimuli import together

BEFORE, STIMULATION, PAUSE, AFTER = "before", "stimulation", "pause", "after"

REGIONS = {
    c: ("left" if c // 8 < 4 else "right") + (
        ", top" if c % 8 < 4 else ", bottom") for c in range(64)
}
SITES = {"left top": (9, 18), "left bottom": (14, 21),
         "right top": (42, 49), "right bottom": (45, 54)}


@dataclass(frozen=True)
class SynchronizationSettings:
    current_ua: float = option(1.0, "Current (uA)", 0.1, 5.0)
    quiet_s: float = option(
        180.0, "Recording before and after (s)", 30, 1200,
        "Bursts are rare, so short recordings give uncertain values.")
    rounds: int = option(30, "Pulses at each of the four sites", 1, 300)
    interval_s: float = option(1.0, "Time between pulses (s)", 0.2, 30)
    pause_s: float = option(10.0, "Pause after the stimulation (s)", 0, 600)


def protocols(s: SynchronizationSettings, seed: int) -> dict[str, Protocol]:
    stimuli = {n: together(n, c, s.current_ua) for n, c in SITES.items()}
    found = {}
    for group in (TREATED, CONTROL):
        order = shuffled(list(SITES), s.rounds,
                         np.random.default_rng([seed, 5]))
        line = Timeline(group, stimuli).rest(BEFORE, s.quiet_s)
        if group == TREATED:
            line.block(STIMULATION, order, s.interval_s, TRAINING)
        else:
            line.rest(STIMULATION, len(order) * s.interval_s)
        found[group] = line.rest(PAUSE, s.pause_s).rest(
            AFTER, s.quiet_s).done()
    return found


def measure(run: Run, s: SynchronizationSettings) -> dict[str, pd.DataFrame]:
    spikes = metrics.usable_part(run.recording).spikes
    regions, spectra, bands, pairs = [], [], [], []
    for name in (BEFORE, AFTER):
        phase = run.protocol.phase(name)
        part = spikes[spikes["timestamp_s"].between(
            phase.start_s, phase.end_s, "left")]
        matrix = channel_correlation_matrix(
            part, metrics.SYNC_BIN_S, phase.start_s, phase.length_s)
        if len(matrix) >= 2:
            place = np.array([REGIONS[int(c)] for c in matrix.index])
            upper = np.triu(np.ones(matrix.shape, bool), 1)
            same = place[:, None] == place[None]
            values = matrix.to_numpy()
            regions.append({
                "phase": name, "within": values[upper & same].mean(),
                "between": values[upper & ~same].mean(),
            })
            if run.culture == 0:
                long = matrix.rename_axis("first").reset_index().melt(
                    "first", var_name="second", value_name="correlation")
                pairs.append(long.assign(phase=name))
        frequencies, power, band = metrics.population_spectrum(
            run.recording, phase.start_s, phase.length_s)
        shown = (frequencies >= 0.5) & (frequencies <= 45)
        spectra.append(pd.DataFrame({
            "phase": name, "frequency_hz": frequencies[shown],
            "power": power[shown]}))
        bands.append(band.assign(phase=name))
    return {
        "trials": trial_table(run),
        "phases": metrics.phase_table(run.recording, run.protocol),
        "regions": pd.DataFrame(
            regions, columns=["phase", "within", "between"]),
        "spectrum": pd.concat(spectra, ignore_index=True),
        "bands": pd.concat(bands, ignore_index=True),
        "correlations": pd.concat(pairs, ignore_index=True)
        if pairs else pd.DataFrame(),
    }


def conclude(tables: dict[str, pd.DataFrame], s: SynchronizationSettings,
             paired: bool) -> Findings:
    phases, regions = tables["phases"], tables["regions"]

    def change(table: pd.DataFrame, value: str, group: str) -> pd.Series:
        return (per_culture(table, value, group, phase=AFTER)
                - per_culture(table, value, group, phase=BEFORE))

    has_control = groups_in(phases)
    index = "synchronization_index"
    rows = []
    if has_control:
        rows += [
            compare(f"Change of the {label}, stimulated against control",
                    change(table, value, TREATED),
                    change(table, value, CONTROL), paired)
            for label, table, value in (
                ("synchronization index", phases, index),
                ("correlation between regions", regions, "between"),
                ("network bursts per minute", phases, "bursts_per_minute"),
                ("firing rate", phases, "rate_hz"),
            )
        ]
    rows.append(compare("Change of the synchronization index, stimulated",
                        change(phases, index, TREATED)))
    tests = test_table(rows)
    before = per_culture(phases, index, TREATED, phase=BEFORE).mean()
    after = per_culture(phases, index, TREATED, phase=AFTER).mean()
    numbers = {"Index before": f"{before:.3f}", "Index after": f"{after:.3f}"}
    text = (f"The synchronization index went from {before:.3f} before the "
            f"stimulation to {after:.3f} after it. ")
    if has_control:
        end = per_culture(phases, index, CONTROL, phase=AFTER).mean()
        numbers["Control after"] = f"{end:.3f}"
        main = tests.iloc[0]
        text += (f"The change beyond the control was "
                 f"{interval(main, '', 3)}, {p_text(main['p_corrected'])}.")
    rate = change(phases, "rate_hz", TREATED).mean()
    numbers["Change of the rate"] = f"{rate:+.2f} Hz"
    return Findings(
        verdict_of(tests, has_control), text, numbers, tests,
        "Correlation also rises when electrodes fire more, so read it "
        f"together with the rate, which changed by {rate:+.2f} Hz here. "
        "Electrodes that fire together need not be connected: a shared input "
        "or a network burst has the same effect. More synchrony is not better "
        "or worse, and is no sign of learning by itself.",
    )


SYNCHRONIZATION = Experiment(
    "synchronization", "Neural Synchronization",
    "Does stimulation change coordination between different regions of the "
    "neuronal network?",
    "After stimulation at four sites, spontaneous activity is more correlated "
    "than before, and more than in cultures without stimulation.",
    "The same recording times without any pulse.",
    SynchronizationSettings, protocols, measure, conclude,
    "Change of the network synchronization index beyond the control",
)
