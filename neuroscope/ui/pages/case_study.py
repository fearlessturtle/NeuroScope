"""A real question answered with NeuroScope, from data to conclusion."""

from __future__ import annotations

import numpy as np
import streamlit as st

from neuroscope.case_studies import eyes
from neuroscope.core.frequency import BANDS
from neuroscope.core.recording import RECORDED, Recording
from neuroscope.exports.files import to_json
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    metrics,
    origin_banner,
    section,
    table,
)
from neuroscope.visualization import study


def render(recording: Recording | None) -> None:
    header(
        "Case Study: Closing Your Eyes",
        "Does alpha power at the back of the head rise when people close "
        "their eyes?", None,
    )
    origin_banner(
        RECORDED, "PhysioNet EEG Motor Movement/Imagery Dataset",
        "Scalp EEG of volunteers",
    )
    found = eyes.published()
    ratio = 10 ** (found["median_db"] / 10)
    st.markdown(
        f"**Yes, in all {found['people']} people measured.** With the eyes "
        f"closed, alpha power was typically {ratio:.0f} times as high as with "
        "the eyes open. This rise has been known for a long time, so the "
        "result also shows that NeuroScope finds a known effect in real "
        "recordings."
    ) if found["rose"] == found["people"] else st.markdown(
        f"**It rose in {found['rose']} of {found['people']} people.** The "
        f"typical change was {found['median_db']:+.1f} dB."
    )
    metrics({
        "Alpha rose in": f"{found['rose']} of {found['people']} people",
        "Median change": f"{found['median_db']:+.1f} dB",
        "95% interval of the median":
            f"{found['low_db']:.1f} to {found['high_db']:.1f} dB",
        "Wilcoxon signed-rank test": f"p = {found['p_value']:.1g}",
    })
    with section():
        chart(study.eyes_spectrum(
            found["frequencies_hz"], found["spectrum_open_db"],
            found["spectrum_closed_db"],
            "Power spectrum at O1, Oz and O2, median of "
            f"{found['people']} people", BANDS["Alpha"],
        ), "eyes_spectrum")
    left, right = st.columns(2)
    people = {n: b["Alpha"] for n, b in found["person_db"].items()}
    with left, section():
        chart(study.person_changes(people, found["median_db"]), "eyes_people")
        st.caption(
            f"The size differs a lot between people, from "
            f"{found['smallest_db']:+.1f} to {found['largest_db']:+.1f} dB. "
            "3 dB is about twice the power."
        )
    with right, section():
        values = found["electrode_db"]
        chart(study.head_map(
            values, {n: eyes.head_position(n) for n in values},
            "Median change of alpha power at every electrode",
        ), "eyes_map")
        st.caption(
            "Seen from above, nose up. The rise is largest at the back, over "
            "the visual cortex. Places are schematic."
        )

    with section("How it was done"):
        st.markdown(
            f"- **Data.** One minute at rest with eyes open (run 1) and one "
            f"with eyes closed (run 2), 64 electrodes at 160 Hz. The first "
            f"{eyes.PEOPLE} of 109 people in the dataset, all of them kept.\n"
            "- **Measure.** Average reference, Welch spectrum with 0.5 Hz "
            "steps, power from 8 to 12 Hz at O1, Oz and O2, and the ratio of "
            "closed to open in decibels.\n"
            "- **Test.** One two-sided Wilcoxon signed-rank test over people. "
            "People, electrodes, band and test were fixed before the results "
            "were seen."
        )
        st.markdown("**What it does not show**")
        st.markdown(
            "- Eyes open always came first, so the order could play a part.\n"
            "- Alpha also changes with drowsiness, which was not measured.\n"
            "- Changes in the other bands were not planned and have no test. "
            "Blinks add slow waves when the eyes are open.\n"
            "- It describes a group and is no test for a single person."
        )
        with st.expander("Other bands and every person"):
            rows = np.round(list(found["band_median_db"].values()), 1)
            st.markdown("Median change in dB: " + ", ".join(
                f"{n} {v:+.1f}" for n, v in zip(found["band_median_db"], rows)
            ))
            import pandas as pd
            data = pd.DataFrame(found["person_db"]).T.rename_axis("person")
            table(data.reset_index(), "eyes_table", "eyes closed study")
            st.download_button(
                "Download all results (JSON)", to_json(found),
                "eyes_results.json", "application/json", on_click="ignore",
            )

    with section("Repeat it yourself"):
        _repeat()

    with section("Source"):
        st.markdown(
            f"[{eyes.DATASET['title']}]({eyes.DATASET['page']}), "
            f"[{eyes.DATASET['license']}]({eyes.DATASET['license_url']}). "
            "This page shows values derived from it. NeuroScope does not "
            "contain the recordings."
        )
        for text in eyes.DATASET["citation"]:
            st.caption(text)
        st.caption(
            "Background: Barry RJ et al. EEG differences between eyes-closed "
            "and eyes-open resting conditions. Clinical Neurophysiology "
            "118(12):2765-2773, 2007. https://ro.uow.edu.au/hbspapers/1640"
        )


def _repeat() -> None:
    if state.is_demo():
        st.info(
            "The online demo does not download recordings. On your own "
            "computer, this section repeats the measurement for any person."
        )
        return
    left, right = st.columns([1, 3])
    person = int(left.number_input("Person", 1, eyes.MAX_PEOPLE, 1))
    agreed = right.checkbox(
        f"Download two recordings ({eyes.PERSON_BYTES / 1e6:.1f} MB) from "
        "PhysioNet's public storage into the data folder. I have read the "
        "licence.", key="eyes_agree",
    )
    folder = "data/eegmmidb"
    if right.button("Measure this person", disabled=not agreed):
        with st.spinner("Downloading and measuring..."):
            eyes.download([person], folder, confirmed=True)
            pair = eyes.load(person, folder)
            st.session_state.eyes_one = (
                person, pair, eyes.measure(pair["open"], pair["closed"])
            )
    one = st.session_state.get("eyes_one")
    if one:
        number, pair, result = one
        change = result["band_change_db"]["Alpha"]
        st.markdown(f"**Person {number}: {change:+.1f} dB.**")
        chart(study.eyes_spectrum(
            result["frequencies_hz"], 10 * np.log10(result["spectrum_open"]),
            10 * np.log10(result["spectrum_closed"]),
            f"Person {number}, O1, Oz and O2", BANDS["Alpha"],
        ), "eyes_one")
        if st.button("Open both recordings for analysis"):
            for state_name in ("open", "closed"):
                state.add(pair[state_name].select())
            st.rerun()
    st.caption("The whole study, about 80 MB of downloads:")
    st.code("python -m neuroscope case-study --download", language="bash")
