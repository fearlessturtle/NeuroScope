"""
The double-slit task as a small program for the CL API of Cortical Labs.

NeuroScope only hands the program out. It uses documented calls, and it stops
when it finds a physical CL1, like the program of the Experiment Builder.
"""

from __future__ import annotations

from neuroscope.core import quantum
from neuroscope.core.teaching import SENSE, DoubleSlit, motor_groups


def as_script(minutes: float) -> str:
    stripes, plain = motor_groups(2)
    return f'''"""
A culture judges the double-slit experiment. Written by NeuroScope for the CL
API of Cortical Labs.

Electrons cross two slits one at a time. If nobody watches which slit they
take, they land in stripes. If somebody does, the stripes are gone. The culture
gets the electrons as pulses, one electrode for each zone of the screen, and
says by its activity whether there are stripes. The electrons are computed from
the textbook formula. Neither the culture nor the CL1 does quantum physics.

Run it with cl-sdk installed (pip install cl-sdk). The simulator of cl-sdk
makes random spikes that do not react to pulses, so nothing is learned there,
and about half of the answers are right by luck. Teach the Neurons in
NeuroScope shows the same task with a simulated network that can learn.

It has never run on a physical CL1. It stops when it finds one, so that nobody
stimulates living neurons by accident. Before you remove that check, have the
program reviewed by the people responsible for the culture.

The feedback follows Kagan et al. 2022,
https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182:
an orderly burst on all electrodes after a success, noise after a failure.
"""

import math
import random

import cl

SENSE = {SENSE!r}      # one electrode for each zone of the screen
STRIPES = {stripes!r}
NO_STRIPES = {plain!r}
ALL = SENSE + STRIPES + NO_STRIPES
MINUTES = {float(minutes)!r}
TICKS_PER_SECOND = 20
ELECTRONS = {DoubleSlit.electrons}
SLIT_NM, APART_NM = {quantum.SLIT_NM}, {quantum.APART_NM}
CURRENT_UA, PULSE_US = 1.0, 160


def land(watched):
    """Zone in which one electron lands, by the chance of quantum physics."""
    while True:
        x = random.uniform(-1, 1)           # in stripes from the middle
        slit = math.pi * x * SLIT_NM / APART_NM
        chance = (math.sin(slit) / slit) ** 2 if slit else 1.0
        chance *= 0.5 if watched else math.cos(math.pi * x) ** 2
        if random.random() < chance:
            return min(len(SENSE) - 1, int((x + 1) / 2 * len(SENSE)))


def main():
    if not cl.is_simulator():
        raise SystemExit("A CL1 was found. Review this program first.")
    pulse = cl.StimDesign(PULSE_US, -CURRENT_UA, PULSE_US, CURRENT_UA)
    watched, shown, votes, right, asked = random.random() < 0.5, 0, 0, 0, 0
    quiet_until = noise_until = tick_number = 0

    with cl.open() as neurons:
        for tick in neurons.loop(ticks_per_second=TICKS_PER_SECOND,
                                 stop_after_seconds=MINUTES * 60):
            tick_number += 1
            if tick_number < noise_until:
                # Noise after a mistake: 5 random pulses per second on each.
                noisy = [c for c in ALL if random.random() < 5 / TICKS_PER_SECOND]
                if noisy:
                    neurons.stim(cl.ChannelSet(*noisy), pulse)
                continue
            if tick_number < quiet_until:
                continue

            # The network fires, and the busier group is its answer.
            spikes = [s.channel for s in tick.analysis.spikes]
            votes += sum(c in STRIPES for c in spikes)
            votes -= sum(c in NO_STRIPES for c in spikes)
            if shown < ELECTRONS:
                neurons.stim(cl.ChannelSet(SENSE[land(watched)]), pulse)
                shown += 1
                continue
            says_watched = votes < 0 or votes == 0 and random.random() < 0.5
            good = says_watched == watched
            right, asked = right + good, asked + 1
            if good:
                # Orderly: 10 pulses at 100 Hz on all of them together.
                neurons.stim(cl.ChannelSet(*ALL), pulse, cl.BurstDesign(10, 100))
                quiet_until = tick_number + 4
            else:
                noise_until = tick_number + 4 * TICKS_PER_SECOND
            watched, shown, votes = random.random() < 0.5, 0, 0

    print(f"{{right}} of {{asked}} answers were right.")


if __name__ == "__main__":
    main()
'''
