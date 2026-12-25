"""What is special about the result of each open-loop experiment."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neuroscope.learning import engine
from neuroscope.learning.experiments import (
    associative,
    habituation,
    retention,
    synchronization,
)
from neuroscope.learning.experiments.base import CONTROL, TREATED
from neuroscope.learning.sessions import Session
from neuroscope.ui.components import chart, metrics, table
from neuroscope.ui.learning import common
from neuroscope.ui.learning.openloop import phases_table
from neuroscope.visualization import learning as charts

READ = ("Dots are means, bars their 95% intervals, and thin lines single "
        "cultures.")


def _groups(session: Session, name: str) -> list[str]:
    have = set(session.tables[name]["group"])
    return [g for g in (TREATED, CONTROL) if g in have]


def pattern(session: Session) -> None:
    accuracy = session.tables["accuracy"]
    last = int(accuracy["test"].max())
    names = {n: "Before" if n == 0 else f"After round {n}"
             for n in range(last + 1)}
    left, right = st.columns(2)
    with left:
        chart(charts.course(
            accuracy, "test", "accuracy", "Trials named correctly", "%",
            names, level=float(accuracy["chance"].iloc[0]),
            level_name="Guessing"), "lab_pattern_accuracy")
    with right:
        chart(charts.course(
            session.tables["similarity"], "test", "similarity",
            "Similarity of the responses", "cosine",
            names), "lab_pattern_similarity")
    st.caption(
        f"{READ} Left: a classifier learns from four fifths of the trials and "
        "names the rest. Right: lower means that two patterns reach more "
        "different electrodes."
    )
    confused = session.tables["confusion"]
    treated = confused[confused["group"] == TREATED]
    for column, test in zip(st.columns(2), (0, last)):
        with column:
            chart(charts.confusion(
                treated[treated["test"] == test],
                f"{names[test]}, trained cultures"),
                f"lab_pattern_confusion_{'first' if test == 0 else 'last'}")
    st.caption("How often each pattern (rows) was named as each other one. "
               "A strong diagonal means that they are told apart.")
    with st.expander("Variability from trial to trial"):
        chart(charts.course(accuracy, "test", "variability",
                            "Variability of the spike count", "Fano factor",
                            names), "lab_pattern_variability")
    phases_table(session)


def associate(session: Session) -> None:
    found = session.tables["responses"]
    names = {associative.BEFORE: "Before", associative.AFTER: "After"}
    left, right = st.columns(2)
    with left:
        chart(charts.course(
            found, "phase", "a_in_b", "A alone, in the electrodes of B",
            "spikes", names), "lab_associative_main")
    with right:
        chart(charts.course(
            found, "phase", "similarity", "Similarity of A and B", "cosine",
            names), "lab_associative_similarity")
    st.caption(
        f"{READ} The electrodes of B were chosen before the pairing: those "
        "that answered B much more than A."
    )
    pairings = session.tables["pairings"].copy()
    size = max(1, int(pairings["pairing"].max()) // 10)
    pairings["block"] = (pairings["pairing"] - 1) // size
    chart(charts.course(
        pairings, "block", "a_in_b_early",
        "During the pairing: A in the electrodes of B, before B comes",
        "spikes", {int(b): f"{b * size + 1} to {(b + 1) * size}"
                   for b in sorted(pairings["block"].unique())},
        "Number of the pairing"), "lab_associative_pairings")
    link = common.per_culture_mean(session.tables["history"],
                                   "rank_correlation", TREATED)
    metrics({
        "Pairings and response, rank correlation": link,
        "Latency of A, before (ms)": common.per_culture_mean(
            found, "a_latency_ms", TREATED, phase=associative.BEFORE),
        "Latency of A, after (ms)": common.per_culture_mean(
            found, "a_latency_ms", TREATED, phase=associative.AFTER),
        "B, after (spikes)": common.per_culture_mean(
            found, "b_evoked", TREATED, phase=associative.AFTER),
    })
    st.caption("Means of the paired cultures. A longer history of pairings "
               "goes with a stronger response when the rank correlation is "
               "above 0.")
    phases_table(session)


def habituate(session: Session) -> None:
    found = session.tables["responses"]
    names = {habituation.BASELINE: "Baseline", habituation.TEST: "After the "
             "series", habituation.RECOVERY: "After the rest"}
    left, right = st.columns(2)
    for column, stimulus, title in (
        (left, "A", "Stimulus A, which was repeated"),
        (right, "B", "Stimulus B, which was not"),
    ):
        with column:
            chart(charts.course(
                found[found["stimulus"] == stimulus], "phase",
                "percent_of_baseline", title, "% of baseline", names,
                level=100, level_name="Baseline"),
                f"lab_habituation_{stimulus}")
    st.caption(
        f"{READ} If only A gets weaker, the culture as a whole is not tired "
        "or damaged. If A comes back after the rest, the change was not "
        "permanent."
    )
    trials = session.tables["trials"]
    series = trials[(trials["phase"] == habituation.SERIES)
                    & (trials["group"] == TREATED)].copy()
    size = max(1, int(series["repeat"].max()) // 12)
    series["block"] = (series["repeat"] - 1) // size
    chart(charts.course(
        series, "block", "percent_of_baseline",
        "Response to A during the series", "% of baseline",
        {int(b): f"{b * size + 1}" if size == 1 else
         f"{b * size + 1} to {(b + 1) * size}"
         for b in sorted(series["block"].unique())},
        "Number of the repetition", 100, "Baseline"),
        "lab_habituation_series")
    phases_table(session)


def synchronize(session: Session) -> None:
    phases, regions = session.tables["phases"], session.tables["regions"]
    names = {synchronization.BEFORE: "Before", synchronization.AFTER: "After"}
    left, right = st.columns(2)
    with left:
        chart(charts.course(
            phases, "phase", "synchronization_index",
            "Network synchronization index", "mean correlation", names),
            "lab_sync_index")
        chart(charts.course(
            phases, "phase", "bursts_per_minute", "Network bursts",
            "per minute", names), "lab_sync_bursts")
    with right:
        chart(charts.course(
            regions, "phase", "between",
            "Correlation between the four regions", "correlation", names),
            "lab_sync_between")
        chart(charts.course(
            phases, "phase", "rate_hz", "Firing rate", "Hz", names),
            "lab_sync_rate")
    st.caption(
        f"{READ} Both recordings are without stimulation. The rate is shown "
        "because correlation rises with it: a change of the index with the "
        "same rate is more convincing."
    )
    pairs = session.tables.get("correlations")
    if pairs is not None and len(pairs):
        st.markdown("**Every pair of electrodes, one stimulated culture**")
        part = pairs[pairs["group"] == TREATED]
        away = part[part["first"] != part["second"]]["correlation"].abs()
        limit = float(np.nanquantile(away, 0.995)) or 1.0
        for column, phase in zip(st.columns(2), names):
            with column:
                chart(charts.correlations(
                    part[part["phase"] == phase], names[phase], limit),
                    f"lab_sync_matrix_{phase}")
    st.markdown("**Rhythms of the population rate**")
    for column, group in zip(st.columns(2), _groups(session, "spectrum")):
        with column:
            chart(charts.spectrum(session.tables["spectrum"], group),
                  f"lab_sync_spectrum_{group}")
    bands = session.tables["bands"].groupby(
        ["band", "group", "phase"], sort=False)["power"].mean().unstack(
        ["group", "phase"])
    bands.columns = [f"{g}, {p}" for g, p in bands.columns]
    table(bands.reset_index(), f"lab_sync_bands_{session.key}",
          "band power of the population rate")
    st.caption("Power from delta to gamma, in spikes²/s². In a culture these "
               "names only label a range of frequencies.")
    phases_table(session)


def retain(session: Session) -> None:
    found = session.tables["responses"]
    names = {retention.BASELINE: "Baseline", retention.IMMEDIATE: "Immediate",
             retention.DELAYED: "Delayed"}
    left, right = st.columns(2)
    with left:
        chart(charts.course(found, "phase", "evoked",
                            "Response to the test pulse", "spikes", names),
              "lab_retention_main")
    with right:
        chart(charts.course(
            found, "phase", "similarity_to_baseline",
            "Similarity to the baseline", "cosine", names),
            "lab_retention_similarity")
    rest = engine.settings_of(session).rest_s / 60
    st.caption(
        f"{READ} Immediate is after a short pause, delayed after another "
        f"{rest:.0f} minutes without stimuli. What stays at the "
        "delayed test beyond the control counts as retained."
    )
    phases_table(session)
