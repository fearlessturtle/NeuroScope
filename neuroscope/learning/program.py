"""
A protocol as a program for the CL API of Cortical Labs.

NeuroScope hands the program out and runs it in the simulator of cl-sdk, but
never on a device. The program uses documented calls and stops when it finds a
physical CL1.
"""

from __future__ import annotations

from neuroscope.exports.files import safe_name
from neuroscope.learning.protocol import Protocol

TICKS_PER_SECOND = 100      # one tick is the finest step of a stimulus


def program_name(key: str, protocol: Protocol) -> str:
    return f"{safe_name(key)}_{safe_name(protocol.group)}.py"


def as_script(protocol: Protocol, title: str) -> str:
    """A program that plays the protocol and records the culture."""
    protocol.check()
    pulses = "".join(
        f"    ({round(time, 3)!r}, {tuple(channels)!r}, {current!r}, "
        f"{width}),\n"
        for time, channels, current, width in protocol.pulses()
    )
    return f'''"""
{title}, {protocol.group} group. Written by NeuroScope's Neural Learning Lab.

The program plays a fixed list of pulses and records one culture for
{protocol.duration_s / 60:.1f} minutes. Afterwards, open the .h5 file together with the protocol
(.json) in NeuroScope, Neural Learning Lab, Experiment History.

Run it with cl-sdk installed (pip install cl-sdk). The simulator of cl-sdk
makes random spikes that do not react to pulses, so no experiment can show a
change there. NeuroScope can run this program with its own simulated culture.

It has never run on a physical CL1. It stops when it finds one, so that nobody
stimulates living neurons by accident. Before you remove that check, have the
protocol and its limits reviewed by the people responsible for the culture.
"""

import sys

import cl

GROUP = {protocol.group!r}
DURATION_S = {protocol.duration_s!r}
TICKS_PER_SECOND = {TICKS_PER_SECOND}

# Seconds from the start, electrodes, current (uA), width of each phase (us).
PULSES = [
{pulses}]


def main(folder=None):
    if not cl.is_simulator():
        raise SystemExit("A CL1 was found. Review this program first.")
    designs = {{
        (current, width): cl.StimDesign(width, -current, width, current)
        for _, _, current, width in PULSES
    }}
    due = 0
    with cl.open() as neurons:
        rate = neurons.get_frames_per_second()
        recording = neurons.record(
            file_suffix="learning_lab", file_location=folder,
            include_raw_samples=False,
            attributes={{"learning_lab_group": GROUP}},
        )
        origin = None
        for tick in neurons.loop(ticks_per_second=TICKS_PER_SECOND,
                                 stop_after_seconds=DURATION_S):
            if origin is None:
                origin = tick.analysis.start_timestamp
            now = (tick.analysis.stop_timestamp - origin) / rate
            while due < len(PULSES) and PULSES[due][0] <= now:
                _, channels, current, width = PULSES[due]
                neurons.stim(cl.ChannelSet(*channels), designs[current, width])
                due += 1
        recording.stop()
        recording.wait_until_stopped()
    print(f"Finished. {{due}} of {{len(PULSES)}} pulses were sent.")


if __name__ == "__main__":
    main(*sys.argv[1:2])
'''
