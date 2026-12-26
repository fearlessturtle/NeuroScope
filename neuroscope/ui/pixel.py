"""
Pixel, the cat that explains the pages, and Nova beside it.

``lines`` is what Pixel says about a page, and ``THINGS`` what it says
about the charts and numbers that it finds there by their titles.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import streamlit as st

from neuroscope import __version__
from neuroscope.ui import explain, state

WEB = Path(__file__).with_name("scenes") / "web"

HELLO = "Hi, I'm Pixel! I explain what is on the screen."

PAGES = {
    "Dashboard": [
        "This is the overview. If it is empty, load an example first: it has "
        "everything you need to look around.",
        "Then the numbers on top describe the recording, and the pictures "
        "below show what the electrodes picked up.",
        "Click me on any page and I go through it with you.",
    ],
    "Guide": [
        "Three things to try, step by step, and how to use your own data.",
    ],
    "Learning Overview": [
        "Six experiments ask the same thing in six ways: does a network change "
        "with what happens to it, and how would we know?",
        "Pick one, press Run the experiment, and come back here. I show the "
        "newest result.",
        "Careful: the cells are simulated, and how they learn was written "
        "into them.",
    ],
    "Pattern Recognition": [
        "The network gets different patterns of pulses. A small program then "
        "guesses from the spikes which one it was. More right guesses mean "
        "that the answers became easier to tell apart.",
    ],
    "Associative Learning": [
        "Like a bell before dinner: signal A comes just before signal B, many "
        "times. Then A comes alone. Does the network answer as if B were "
        "coming?",
    ],
    "Habituation": [
        "Like a ticking clock that you stop hearing. One signal comes again "
        "and again, and the answer to it gets weaker. A second signal shows "
        "that the network is not just tired.",
    ],
    "Reward-Based Learning": [
        "The network answers, and is told how good that was. Four other groups "
        "get other kinds of feedback, so we see what the feedback did.",
    ],
    "Neural Synchronization": [
        "Do the cells fire together more after we nudged them? Like applause "
        "that falls into one rhythm.",
    ],
    "Memory & Retention": [
        "First a test, then training, then a test at once and one much later. "
        "What is still there at the end was kept.",
    ],
    "Neurons at the Piano": [
        "Simulated cells learn four bars of a sonata. They hear if a key was "
        "right, and nothing else. At first it sounds terrible. I left the "
        "room.",
        "Then they sleep, all silent and all awake together, once a second. "
        "Shh.",
        "Next to them sits another kind of network, written from scratch. It "
        "learns the piece in seconds and makes up its own bars.",
    ],
    "Neural Behavior Lab": [
        "Here the network plays: the double slit and the qubit lock from "
        "quantum physics, a maze, and shapes. My favourite is the double slit.",
        "Move the sliders and watch the stripes disappear. Then see whether "
        "the network can tell the difference.",
        "Careful: it learns a task. It does not understand physics.",
    ],
    "Experiment History": [
        "Every experiment you ran is here. Compare them, write a note, or "
        "throw one away.",
    ],
    "Scientific Documentation": [
        "The long version, for when you want to know it exactly. Type a word "
        "to find the right part.",
    ],
    "Settings": [
        "Here you choose how the analysis works and how the app looks. The "
        "defaults are fine to start with.",
        "A change applies to all results from then on.",
    ],
}

# title prefix: text; longer prefixes first
_RATE = ("How often a contact fires, in spikes per second. A high value means "
         "busy.")
_LINKS = ("Dots are contacts and lines join those that act together. Clumps "
          "are groups. A line does not prove a physical wire.")
_BURST = "A burst is a fast volley of spikes followed by a pause."
THINGS = {
    "duration": "How long the recording is.",
    "sampling rate": "How many times per second the voltage was measured. "
                     "Spikes are so short that it takes thousands.",
    "channels: good": "Contacts whose signal looks clean.",
    "channels: check": "Contacts that need a look before you trust them.",
    "channels: poor": "Contacts with a bad signal. Better leave them out.",
    "channels with artifacts": "Contacts on which a disturbance was found.",
    "channels with bursts": "Contacts that fired in volleys at least once.",
    "channels": "One channel is one contact on the chip. It is not one cell.",
    "active channels": "Contacts that fired at least now and then.",
    "signal quality": "A grade for each contact. Green is good, and each "
                      "other colour comes with a reason in the table.",
    "signal by channel": "The voltage of each contact as a line. Sharp "
                         "needles are spikes, and a thick fuzzy band is "
                         "noise.",
    "median noise": "The usual height of the hiss. Smaller is better.",
    "rms": "How strong the signal swings on average, noise included.",
    "artifacts by channel": "How many disturbances each contact had, such as "
                            "movement or a loose plug.",
    "first artifact": "The first moment that looks like a disturbance and "
                      "not like cells.",
    "artifacts": "Disturbances that do not come from cells, such as "
                 "movement.",
    "power spectral density": "Slow rhythms are on the left, fast ones on the "
                              "right. A bump means that this rhythm stands "
                              "out. A thin needle at 50 or 60 is usually the "
                              "power socket.",
    "power spectrum at": "Slow rhythms are on the left, fast ones on the "
                         "right. Look at the hill near 10: it is much higher "
                         "with the eyes closed.",
    "spectrogram": "The rhythms over time. Brighter means stronger. A bright "
                   "line is a steady rhythm, a bright column a short event.",
    "share of power": "How the strength is split between slow and fast "
                      "rhythms.",
    "spike raster": "One row for each contact, one mark for each spike. A "
                    "stripe from top to bottom means that many fired at the "
                    "same moment.",
    "spikes and network bursts": "Every mark is a spike. The shaded times are "
                                 "bursts that many contacts joined.",
    "spikes in bursts": "The share of spikes that belong to a volley.",
    "spike waveforms": "The shape of the spikes on one contact, laid on top "
                       "of each other. Similar shapes suggest a clean signal.",
    "spikes": "A spike is the tiny electric pulse of a nerve cell. This is "
              "how many were found.",
    "population firing rate": "All contacts together: spikes per second over "
                              "time. A peak means that many fired at once.",
    "population rate around": "What all contacts did just before and after "
                              "the event, averaged. A jump after zero is an "
                              "answer.",
    "population rate": "Spikes per second of all contacts together.",
    "population activity": "The whole network as one moving dot. Similar "
                           "moments lie close together.",
    "firing rate on the array": "Each column stands on its contact. Taller "
                                "and brighter means busier.",
    "firing rate by channel": "A bar for each contact. Most fire rarely, so a "
                              "few tall bars are normal.",
    "firing rate over time": "One row for each contact. Bright fields are "
                             "busy moments.",
    "firing rate": _RATE,
    "rate per active channel": _RATE,
    "activity over time": "The same array, moment by moment. Press Play.",
    "activity by electrode": "The array from above. Brighter means busier.",
    "change in rate after": "How much busier or calmer each contact became "
                            "after the event.",
    "inter-spike intervals": "How long a contact waits until its next spike. "
                             "A peak on the far left means fast volleys.",
    "irregularity": "Is the firing even like a clock, or random? About 1 is "
                    "random, and near 0 is like a clock.",
    "median interval": "The usual pause between two spikes.",
    "median cv": "How uneven the pauses are. About 1 is random, and near 0 is "
                 "like a clock.",
    "median lvr": "How uneven neighbouring pauses are. About 1 is random.",
    "bursts by channel": _BURST + " A bar shows how many each contact had.",
    "bursts": _BURST,
    "channel bursts": _BURST + " These are counted on single contacts.",
    "network bursts": "Moments in which many contacts fire together, like "
                      "applause.",
    "mean network burst duration": "How long such a shared moment lasts.",
    "sttc between channels": "Every contact is on both sides, and each field "
                             "compares two of them. Red means that they fire "
                             "together. Ignore the diagonal.",
    "mean sttc": "How much pairs of contacts fire together. 0 is chance, 1 is "
                 "always.",
    "synchronization index": "One number for how much the network fires "
                             "together. 0 is chance, 1 is always.",
    "graph density": "The share of possible links that were found.",
    "density": "The share of possible links that were found.",
    "links": "Pairs of contacts that act together strongly enough to count.",
    "mean clustering": "How often the friends of a contact are friends of "
                       "each other.",
    "strongly linked": _LINKS,
    "network by": _LINKS,
    "3d correlation network": _LINKS,
    "variance explained": "How much of the activity a few patterns can "
                          "describe. A steep start means that few are enough.",
    "share of bursts joined": "How reliably each contact takes part when the "
                              "network bursts.",
    "median delay": "Who tends to fire first in a burst, and who follows.",
    "change of alpha power": "One dot for each person. Above zero means that "
                             "the rhythm grew when the eyes closed.",
    "median change of alpha": "The head from above. Brighter means that the "
                              "rhythm grew more there, mostly at the back.",
    "median change": "The person in the middle, if you line all up.",
    "alpha rose in": "In how many people the effect appeared.",
    "95% interval": "The range that most likely holds the true value.",
    "wilcoxon": "How surprising the result would be by pure chance. A tiny p "
                "means very surprising.",
    "right notes over": "Only the lines with honest feedback climb. Look at "
                        "the steps between two lessons: who slept has kept "
                        "more.",
    "right notes": "How many keys were the right ones. Guessing gives 11%.",
    "twins kept awake": "The twins that had to stay awake.",
    "random feedback, end": "The twins that were praised at random.",
    "lost in a break": "How much worse a lesson starts than the last one "
                       "ended.",
    "played": "Bright marks are right keys, the others "
                                     "are wrong. Before the lessons it is "
                                     "guessing.",
    "the last sleep": "All electrodes are silent and then active together. "
                      "These are slow waves.",
    "how wrong it is": "The error falls while it reads the piece again and "
                       "again.",
    "next triplet note": "How often its first choice is the sonata's own "
                         "note.",
    "next bass chord": "The same for the left hand.",
    "next note of the tune": "The same for the melody.",
    "bars that are new": "Bars that are not in the sonata. They can still be "
                         "ugly.",
    "what it composed": "New music. The colours are the three parts.",
    "what the recording played": "The electrodes choose among the three notes "
                                 "of each chord. Shaded parts are silences.",
    "good moves during": "If only the taught line climbs, teaching worked. If "
                         "all climb, something else did it.",
    "right answers during": "If only the taught line climbs, teaching worked. "
                            "If all climb, something else did it.",
    "good moves over": "If only the contingent line climbs, honest feedback "
                       "did it. If all climb, something else did.",
    "right answers over": "If only the contingent line climbs, honest "
                          "feedback did it. The dashed line is the best that "
                          "anyone can reach.",
    "electrons on the screen": "Tall bars are places where many electrons "
                               "landed. Stripes mean that nobody knows which "
                               "slit they took.",
    "each electron is one dot": "Every dot is one electron. One dot tells you "
                                "nothing, but many together show the pattern.",
    "how often the qubit answers up": "The line is what quantum physics "
                                      "expects, and the dot is what came out. "
                                      "More qubits bring it closer.",
    "chance of up": "The odds that a qubit at this angle answers up.",
    "answered up": "What the qubits answered when they were measured.",
    "network synchronization index": "One number for how much the network "
                                     "fires together. Compare the treated "
                                     "group with the control.",
    "trials named correctly": "How often the program guessed the right "
                              "pattern. The dotted line is pure guessing.",
    "similarity of": "How alike two answers are. 1 means the same electrodes, "
                     "0 means different ones.",
    "a alone": "How strongly signal A alone now reaches the place that used to "
               "answer only B.",
    "stimulus a, which was repeated": "The answer to the signal that came "
                                      "again and again. Lower than 100 means "
                                      "that it got weaker.",
    "stimulus b, which was not": "The answer to the other signal. If it stays "
                                 "up, the network is not just tired.",
    "response to a during": "The answer to the same signal, over and over. "
                            "Watch it fall.",
    "response to the test pulse": "How many spikes the same test gets before, "
                                  "right after and long after the training.",
    "response trend": "Every dot is the answer to one signal. The grey band "
                      "is the training.",
    "evoked spikes": "How many extra spikes each signal got.",
    "correlation between the four": "Do far corners of the chip fire "
                                    "together? Higher means yes.",
    "current experiment": "What is running right now, or what ran last.",
    "saved sessions": "How many experiments you have kept.",
    "before the lesson": "The strength of each connection at the start. "
                         "Nothing is learned yet, so all look alike.",
    "after the lesson": "The same connections later. Good ones became "
                        "stronger, and useless ones faded.",
    "taught, at the start": "The score of the taught networks before they "
                            "learned.",
    "taught, at the end": "Their score at the end. Compare it with the two "
                          "groups beside it.",
    "random feedback": "These got as much feedback, but at random. They show "
                       "what luck and practice alone can do.",
    "no feedback": "These got no feedback at all.",
    "followed within": "How often the stimulated contact fired right after "
                       "the trigger. Compare the loop with the control.",
    "rate around trigger": "What happened just before and after a trigger "
                           "spike. A peak on the right is an answer.",
    "closed loop": "Blue marks are spikes, and orange ones are pulses that "
                   "the rule sent.",
    "replay of the closed loop": "The simulated array during the "
                                 "experiment.",
}


def lines(title: str) -> list[str]:
    """What Pixel says about a page."""
    if title in PAGES:
        return PAGES[title]
    place = next((p for p in (explain.ARRAY, *explain.PLACES)
                  if p.title == title), None)
    if place is None:
        return [f"This is {title}. Rest your pointer on a chart, and I tell "
                "you what it shows if I know it."]

    def low(text: str) -> str:
        return text[0].lower() + text[1:]

    return [place.what, f"Think of it as {low(place.like)}",
            f"Careful: {low(place.careful)}"]


@cache
def _pair():
    return st.components.v2.component(
        "neuroscope_pixel", html="<span></span>",
        css="", js=(WEB / "mascot.js").read_text("utf-8"),
        isolate_styles=False,
    )


@cache
def _style() -> str:
    return (WEB / "mascot.css").read_text("utf-8")


def show(title: str) -> None:
    """Put Nova and Pixel in the corner of the page."""
    base = (st.get_option("server.baseUrlPath") or "").strip("/")
    st.html(f"<style>{_style()}</style>")
    with st.container(key="ns_pixel"):
        _pair()(
            key="pixel", data={
                "page": title, "lines": lines(title), "hello": HELLO,
                "things": [list(t) for t in THINGS.items()],
                "version": __version__,
                "look": state.look(), "motion": state.motion(),
                "films": (f"/{base}" if base else "")
                + "/component/neuroscope.ui.scenes.neuroscope_scene/",
            },
        )
