"""
What NeuroScope is for and what everything in it means, in plain words.

The page "What Everything Means" and the 3D world show the same texts.
"""

from __future__ import annotations

from dataclasses import dataclass

EXHIBITION = "https://fearlessturtle.github.io/player-piano/"

IN_SHORT = (
    "Nerve cells talk with tiny electrical pulses. Electrodes can listen, "
    "but what they pick up is thousands of numbers per second. NeuroScope "
    "turns those numbers into pictures and measurements that a person can "
    "read, and says beside each one how far it can be trusted."
)

WHY = [
    ("What is it for?",
     "Researchers grow nerve cells on chips, place probes in tissue, or put "
     "sensors on the scalp. All of them end up with the same problem: long "
     "recordings that nobody can read by eye. NeuroScope opens these "
     "recordings and answers the usual first questions. Is the signal clean? "
     "Which channels are active? Do they act together? Did something change?"),
    ("Who is it for?",
     "Students who want to see how such an analysis works, researchers who "
     "want a quick and honest first look, and anyone who is curious. You need "
     "no lab and no device. The app makes example data, and it includes the "
     "result of a study on public recordings of 30 people."),
    ("What can it not do?",
     "It cannot read thoughts, and it must not be used for diagnosis or "
     "treatment. It measures electrical activity. What that activity means "
     "for a person or an animal needs an experiment that asks that question."),
]


@dataclass(frozen=True)
class Step:
    """One step of the story that starts from zero."""

    title: str
    text: str
    like: str
    drawing: str
    page: str | None = None


BASICS = [
    Step("Your body runs on messages",
         "When you touch something hot, your hand pulls back before you think "
         "about it. A message raced from your finger and an answer came back. "
         "The cells that carry such messages are called nerve cells, or "
         "neurons. Your brain has about 86 billion of them.",
         "A huge crowd in which everybody passes notes.", "messages"),
    Step("What one nerve cell does",
         "It has branches that listen to other cells. It adds up what it "
         "hears. If that is enough, it sends its own message down a long arm "
         "to the next cells. If not, it stays silent.",
         "A person who only passes on a rumour after hearing it from enough "
         "friends.", "neuron"),
    Step("The message is a tiny electric pulse",
         "It is called a spike. It lasts about a thousandth of a second, and "
         "all spikes of a cell look nearly the same. So the message is not in "
         "the shape of a spike. It is in when the cell fires, and how often.",
         "Knocking on a wall: every knock sounds alike, but the pattern can "
         "say something.", "spike", "Spike Analysis"),
    Step("How can anyone hear that?",
         "With an electrode, a metal contact thinner than a hair, placed next "
         "to the cells. When a cell fires, the voltage at the contact twitches "
         "a little. The contact hears every cell nearby, all mixed together.",
         "A microphone in a crowded room.", "electrode", "Signal Analysis"),
    Step("Nerve cells can live in a dish",
         "Scientists can turn skin or blood cells into stem cells, and those "
         "into nerve cells. In a warm dish with food they grow branches and "
         "start to fire. This is called a culture. It is alive, but it is not "
         "a brain: it has no eyes, no ears, no body and far fewer cells.",
         "A few houseplant cuttings in a glass, not a forest.", "dish"),
    Step("Put electrodes under the dish",
         "Now many contacts listen at once, in a grid. That is an electrode "
         "array. The CL1, a device by the company Cortical Labs, has 64 of "
         "them. They work in both directions: they can listen, and they can "
         "give the cells a small electric nudge, called stimulation.",
         "A piano keyboard that also hears you.", "array",
         "3D Neural Visualization"),
    Step("What comes out is a flood of numbers",
         "Every contact is measured 25,000 times per second. With 64 contacts "
         "that makes 1.6 million numbers every second. Nobody can read that. "
         "This is where NeuroScope comes in: it turns the numbers into "
         "pictures and a few clear measurements.",
         "Turning a pile of receipts into one page that says what you spent.",
         "numbers", "Dashboard"),
    Step("Four questions answer most of it",
         "Is the signal clean, or is it noise? Who fires, and when? Is there a "
         "rhythm? Who fires together with whom? Every analysis page in "
         "NeuroScope answers one of these.",
         "A doctor who first checks pulse, temperature and breathing.",
         "questions", "Neural Network Analysis"),
    Step("Can cells learn a game?",
         "Give them one. Nudges tell the cells what happens, and their firing "
         "is the answer. After a good one they get a calm, orderly signal, "
         "and after a bad one a burst of noise. In 2022 researchers reported "
         "that cells in a dish got better at a simple video game this way. In "
         "NeuroScope you can try the idea with a simulated network and an "
         "experiment from quantum physics.",
         "The game of hot and cold, played without words.", "loop",
         "Teach the Neurons"),
    Step("How not to fool yourself",
         "Results can come from luck. So you always run the same thing again "
         "without the part you are testing. This is the control. Only if the "
         "taught group beats it did the teaching matter. And always check the "
         "label that says where data comes from: measured, or made by a "
         "computer.",
         "Tasting two cakes without knowing which one has the secret "
         "ingredient.", "control", "Methods and Limits"),
]


@dataclass(frozen=True)
class Chart:
    """How to read one kind of chart."""

    name: str
    shows: str
    read: str
    page: str


CHARTS = [
    Chart("Voltage trace", "The voltage of each contact as a line, with time "
          "from left to right.",
          "A calm line with a few sharp needles is good: the needles are "
          "spikes. A thick, fuzzy band is noise. A big slow swing is often "
          "movement.", "Signal Analysis"),
    Chart("Spike raster", "One row for each contact, and one mark for each "
          "spike.",
          "Dense rows belong to busy contacts. A stripe from top to bottom "
          "means that many fired at the same moment.", "Spike Analysis"),
    Chart("Firing rate", "A bar for each contact: how many spikes it had per "
          "second.",
          "Tall means busy. Most contacts fire rarely, so a few tall bars are "
          "normal.", "Spike Analysis"),
    Chart("Pauses between spikes", "How long a contact waits until its next "
          "spike.",
          "A peak on the far left means fast volleys. A wide hill means "
          "irregular firing.", "Spike Analysis"),
    Chart("Spectrum", "How strong each speed of rhythm is. Slow waves are on "
          "the left, fast ones on the right.",
          "A bump means that this rhythm stands out. A thin spike at 50 or 60 "
          "is almost always the power socket.", "Frequency Analysis"),
    Chart("Spectrogram", "The spectrum over time. Brighter means stronger.",
          "A bright horizontal line is a steady rhythm. A bright column is a "
          "short event that touches all speeds, often a disturbance.",
          "Frequency Analysis"),
    Chart("Connection matrix", "A square with every contact on both sides. "
          "Each field compares two of them.",
          "Strong colours mean that the two rise and fall together, or "
          "opposite to each other. The diagonal compares each contact with "
          "itself, so ignore it.", "Neural Network Analysis"),
    Chart("Network", "Dots are contacts, and lines join those that act "
          "together.",
          "Clumps are groups. A dot with many lines is a hub. A line does not "
          "prove that a physical wire exists between the two.",
          "Neural Network Analysis"),
    Chart("Learning curve", "The score in a game over the lesson, for the "
          "taught networks and for two groups that got no useful feedback.",
          "If only the taught line climbs, teaching worked. If all climb, "
          "something else did it. If none climbs, nothing was learned.",
          "Teach the Neurons"),
]


@dataclass(frozen=True)
class Place:
    """One page of the app, as a place in the world."""

    title: str
    name: str
    question: str
    what: str
    like: str
    careful: str
    model: str = ""


PLACES = [
    Place(
        "What Everything Means", "Start here",
        "What am I looking at?",
        "The whole topic from zero in ten short steps, how to read each "
        "chart, a dictionary, and answers to common questions.",
        "The information board at the entrance of a museum.",
        "It keeps things simple. Methods and Limits has the exact version "
        "with references.",
        "An illustrated nerve cell: branches that listen, the cell body, and "
        "one long arm that passes pulses on. It is a drawing, not data.",
    ),
    Place(
        "Data Acquisition", "Data Acquisition",
        "Where do the recordings come from?",
        "Open a file, connect a device, follow a live signal, or make example "
        "data whose right answers are known.",
        "The microphone and the record shelf.",
        "Each recording carries a label: recorded, simulated, synthetic or "
        "unknown. Check it before you believe a result.",
        "A probe with electrode contacts above a dish. It is a drawing.",
    ),
    Place(
        "Signal Analysis", "Signal Analysis",
        "Is this signal clean enough to use?",
        "The voltage of each channel over time, with filters, removal of "
        "disturbances and a quality grade for every channel.",
        "Turning down the hiss on an old tape.",
        "Every filter changes the signal a little. The app lists each step "
        "that was applied.",
    ),
    Place(
        "Frequency Analysis", "Frequency Analysis",
        "Which rhythms does the signal hold?",
        "How strong each speed of wave is, from slow delta to fast gamma, and "
        "how that changes over time.",
        "The bars on a music player: bass on the left, treble on the right.",
        "A strong rhythm does not name its cause. Muscles and power lines "
        "have rhythms too.",
        "A real result: the median spectrum of 30 people with the eyes open "
        "and closed. The peak near 10 Hz is the alpha rhythm.",
    ),
    Place(
        "Spike Analysis", "Spike Analysis",
        "When does each channel fire, and in what pattern?",
        "Every spike as a dot, firing rates, pauses between spikes, bursts, "
        "and the answer to stimuli.",
        "Listening for single claps, then for applause.",
        "An electrode can pick up several cells, so one channel is not one "
        "cell.",
        "The spikes of the array in front of you. Height is the channel, and "
        "time runs from left to right.",
    ),
    Place(
        "Neural Network Analysis", "Neural Network",
        "Which channels act together?",
        "Links between channels that are active at the same time, the groups "
        "they form, and bursts that sweep across the array.",
        "Working out who are friends by seeing who arrives together.",
        "A link means a shared pattern. It does not prove a physical "
        "connection or that one channel drives the other.",
        "The links found in this recording. Channels that act together are "
        "drawn close together.",
    ),
    Place(
        "Comparison", "Comparison",
        "What is different between two recordings?",
        "Up to eight recordings side by side, for example before and after a "
        "treatment.",
        "Two photos of the same street, a year apart.",
        "A difference between two recordings can be chance. It takes repeats "
        "to know.",
        "Two empty arrays. Open the page to compare your own recordings.",
    ),
    Place(
        "Experiment Builder", "Experiment Builder",
        "What happens if the system answers back?",
        "Write a rule such as \"when this channel fires, stimulate that "
        "one\" and test it on a simulated network, against a control.",
        "A thermostat: it measures, decides, acts, and measures again.",
        "Everything here is simulated. It shows that the rule works, not how "
        "living cells would react.",
        "A diagram of the loop: a trigger on one side, a pulse to the other.",
    ),
    Place(
        "Teach the Neurons", "Teach the Neurons",
        "Can a network learn to play a game?",
        "A simulated network judges the double-slit experiment of quantum "
        "physics, unlocks a qubit, looks for food or tells shapes apart. It "
        "gets orderly pulses after a good move and noise after a bad one. "
        "Two other groups get no useful feedback.",
        "Training a puppy, next to two puppies that get treats at random or "
        "not at all.",
        "The network is simulated, and its way of learning is built in. It "
        "learns a task about quantum physics. Neither it nor a living cell "
        "works by quantum physics here.",
        "A real run of the simulation. White dots are electrons behind two "
        "slits. They pile up in stripes, blue, unless the path is watched, "
        "orange. The network has to tell the two apart, before and after ten "
        "minutes of lessons.",
    ),
    Place(
        "Case Study: Closing Your Eyes", "Closing Your Eyes",
        "Does it work on real people?",
        "A complete small study on public EEG recordings. When 30 people "
        "closed their eyes, their alpha waves grew stronger, as expected.",
        "Testing a new scale with a weight you already know.",
        "The effect has been known for almost a century. Finding it shows "
        "that the analysis works, not something new about the brain.",
        "A real result: each beam is one electrode, and its length is the "
        "median rise of alpha waves. The three rings mark the electrodes "
        "that were chosen before the test.",
    ),
    Place(
        "Data Export", "Data Export",
        "How do I take the results with me?",
        "A PDF report, tables, figures, and a zip with all settings, so that "
        "someone else can repeat the analysis.",
        "The receipt that lists every item.",
        "The label that says where the data came from goes into every export.",
        "Stacked glass slides. They are a drawing.",
    ),
    Place(
        "Methods and Limits", "Methods and Limits",
        "How is each number worked out?",
        "The idea, the assumptions, the limits and the scientific references "
        "of every method.",
        "The recipe behind the dish.",
        "A correct calculation can still answer the wrong question.",
        "Pillars of glass. They are a drawing.",
    ),
]

ARRAY = Place(
    "3D Neural Visualization", "The electrode array",
    "What is happening on the chip right now?",
    "Every gold disc is an electrode. The light column above it shows how "
    "often it fired, and it flashes at the moment of each recorded spike.",
    "A city at night, seen from above: you see which windows light up, not "
    "who lives there.",
    "The cells are drawn to give a feeling for the place. NeuroScope knows "
    "where the electrodes are, never where the cells are.",
)

CAT = {
    "hello": [
        "Hi, I'm Pixel! That's Nova. We'll show you around. Never heard of "
        "this topic? Press \"What is this?\" and start from zero.",
        "Behind us is an electrode array: a chip that listens to nerve "
        "cells. The lights show how busy each contact is.",
    ],
    "start": [
        "Hold W to fly and drag to look around. Shift is faster. I stay "
        "next to Nova. Click me whenever you want something explained.",
    ],
    "lost": [
        "This is the laboratory. In the middle is the electrode array, and "
        "around it are twelve places, one for every kind of analysis.",
        "Fly to a round platform and ask me again, or press M and pick a "
        "place.",
    ],
}

COLORS = [
    ("Taller and brighter", "More of what the label says, for example more "
     "spikes per second."),
    ("White flash", "One recorded spike, at its own time."),
    ("Amber flash", "A stimulation pulse in a simulated experiment."),
    ("Red and blue lines", "Red links rise and fall together. Blue links do "
     "the opposite."),
    ("The laboratory, its screens, the cells and the character", "Drawn for "
     "atmosphere. They hold no measurement."),
]

ORIGINS = [
    ("● RECORDED", "Measured by a device, according to the source."),
    ("◈ SIMULATED", "Made by a simulator, such as the one from Cortical "
     "Labs."),
    ("◇ SYNTHETIC", "Made by NeuroScope from a formula, so the right answer "
     "is known. Not biological."),
    ("? UNKNOWN", "The file does not say. Treat it with care."),
]

WORDS = {
    "Alpha waves": "A brain rhythm of 8 to 12 waves per second. It grows when "
                   "people close their eyes and relax.",
    "Artifact": "Something in the signal that does not come from cells, such "
                "as a blink or a moving cable.",
    "Array (MEA)": "Many electrodes in a grid under a culture of cells. MEA "
                   "stands for micro-electrode array.",
    "Band": "A range of rhythms with a name, such as delta, theta, alpha, "
            "beta and gamma.",
    "Burst": "Many spikes in quick succession, followed by a pause.",
    "Channel": "The signal of one electrode.",
    "Closed loop": "The system measures, decides by a rule, acts, and "
                   "measures again.",
    "Coherence": "How steadily two signals keep the same rhythm.",
    "Control": "The same experiment without the part that is being tested. "
               "Without one, you cannot tell an effect from chance.",
    "Culture": "Living cells that grow in a dish.",
    "Decibel (dB)": "A way to write ratios. Ten decibels more is ten times "
                    "the power.",
    "EEG": "Sensors on the scalp that pick up the summed activity of very "
           "many cells. It cannot show single spikes.",
    "Electrode": "A small metal contact that picks up voltage.",
    "Feedback": "What comes back after an action and says how it went.",
    "Filter": "Takes out waves that are too slow, too fast, or come from "
              "power lines.",
    "Firing rate": "Spikes per second, written in hertz (Hz).",
    "Hub": "A channel with many links.",
    "Motor electrodes": "The contacts whose spikes decide the move in a "
                        "game.",
    "Neuron": "A nerve cell. It passes on signals with electrical pulses and "
              "chemicals.",
    "Network burst": "A burst that many channels take part in at about the "
                     "same time.",
    "Noise": "Random changes in the signal that hide what you look for.",
    "Raster": "A chart with a row for each channel and a mark for each "
              "spike.",
    "Sampling rate": "How many times per second the voltage is measured. "
                     "Spikes need thousands.",
    "Sensory electrodes": "The contacts that tell the cells what happens in "
                          "a game.",
    "Simulation": "A computer imitates something. It shows what follows from "
                  "the rules it was given, not what nature does.",
    "Spectrum": "How strong each rhythm in a signal is.",
    "Spike": "The short electrical pulse of a firing cell, about a "
             "thousandth of a second long.",
    "Stimulation": "A small current sent into an electrode to make cells "
                   "react.",
    "STTC": "Spike time tiling coefficient. It says how often two channels "
            "fire close together, from -1 to 1, corrected for how much they "
            "fire.",
    "Threshold": "The limit above which something counts, for example as a "
                 "spike or as a link.",
    "wPLI": "Weighted phase lag index. It finds signals that follow each "
            "other with a delay, and ignores what reaches two sensors at the "
            "same instant.",
}

QUESTIONS = [
    ("Are these real brain cells?",
     "Look at the label at the top of a page. The example array is synthetic, "
     "made by a formula. The eye study uses real recordings of people. The "
     "glowing cells in the 3D world are drawings. The network that learns "
     "games is simulated."),
    ("Is this connected to a living culture?",
     "Not unless you connect a device. NeuroScope can record from a Cortical "
     "Labs CL1 or its simulator. Its experiments run on simulators only, and "
     "it never stimulates a physical CL1."),
    ("Do the cells know that they play a game?",
     "Nobody has shown that. A culture gets pulses and answers with pulses. "
     "Changing its answers is learning in a narrow sense, as a thermostat "
     "app learns when you come home. It does not mean that it feels or "
     "understands anything."),
    ("Why should I believe a result?",
     "The methods are tested on data with known answers, and the eye study "
     "finds an effect that is known. Beside each result you can open what "
     "the method assumes and where it fails."),
    ("Which numbers should I look at first?",
     "Start with channel quality. If the signal is poor, the rest means "
     "little. Then look at the firing rate, bursts and links."),
    ("Do I have to use the 3D world?",
     "No. Everything is in the menu on the left, and Settings, Appearance "
     "has simpler looks."),
]
