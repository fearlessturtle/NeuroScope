"""The whole topic from zero, and what everything in the app means."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.methods import DISCLAIMER
from neuroscope.core.recording import Recording
from neuroscope.ui import explain
from neuroscope.ui.components import header
from neuroscope.ui.drawings import picture


def render(recording: Recording | None) -> None:
    header(
        "What Everything Means",
        "For everyone. You need to know nothing about cells, brains or "
        "computers.", None,
    )
    basics, why, places, charts, signs, words, questions = st.tabs([
        "Start from zero", "What is it for?", "The pages", "Reading charts",
        "Colours and labels", "Words", "Questions",
    ])
    with basics:
        st.markdown("#### Ten short steps, about five minutes.")
        for number, step in enumerate(explain.BASICS, 1):
            with st.container(border=True):
                left, right = st.columns([2, 3], vertical_alignment="center")
                left.html(
                    f'<img src="{picture(step.drawing)}" alt="" '
                    'style="width:100%">'
                )
                with right:
                    st.markdown(f"#### {number}. {step.title}")
                    st.markdown(step.text)
                    st.markdown(f"*Think of it as: {_small(step.like)}*")
                    if step.page:
                        _link(step.page)
    with why:
        st.markdown(f"#### {explain.IN_SHORT}")
        for title, text in explain.WHY:
            st.subheader(title)
            st.markdown(text)
    with places:
        for place in (explain.ARRAY, *explain.PLACES[1:]):
            with st.expander(f"**{place.title}**: {place.question}"):
                st.markdown(place.what)
                st.markdown(f"**Think of it as:** {_small(place.like)}")
                st.markdown(f"**Careful:** {place.careful}")
                _link(place.title)
    with charts:
        for chart in explain.CHARTS:
            with st.container(border=True):
                st.markdown(f"**{chart.name}.** {chart.shows}")
                st.markdown(f"**How to read it:** {chart.read}")
                _link(chart.page)
    with signs:
        st.markdown("In the 3D world and the 3D charts:")
        for name, text in explain.COLORS:
            st.markdown(f"**{name}.** {text}")
        st.markdown("Every page and export says where the data comes from:")
        for name, text in explain.ORIGINS:
            st.markdown(f"**{name}.** {text}")
    with words:
        find = st.text_input("Find a word", key="find_word").strip().lower()
        shown = {
            w: t for w, t in explain.WORDS.items() if find in f"{w} {t}".lower()
        }
        if not shown:
            st.info("No word matches. Try a shorter one.")
        for word, text in shown.items():
            st.markdown(f"**{word}.** {text}")
    with questions:
        for title, text in explain.QUESTIONS:
            with st.expander(title):
                st.markdown(text)
    st.info(DISCLAIMER)


def _small(text: str) -> str:
    return text[0].lower() + text[1:]


def _link(title: str) -> None:
    pages = st.session_state.get("pages")
    if pages:
        st.page_link(pages[title], label=f"Open {title}")
