"""
Fits a recording to the protocol that was played while it was made.

A device sends a pulse a little later than planned. The recording knows when
it really came, so the times of the trials are taken from there.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from neuroscope.core.recording import Recording
from neuroscope.learning.protocol import Protocol

MOST_LATE_S = 0.1


def pulse_times(recording: Recording) -> tuple[np.ndarray, np.ndarray]:
    """Time and electrode of every recorded pulse, in order."""
    events = recording.events
    if events is None or "channel" not in events or not len(events):
        return np.empty(0), np.empty(0, int)
    pulses = events[events["event"] == "stimulation"].sort_values(
        "timestamp_s", kind="stable")
    return (pulses["timestamp_s"].to_numpy(float),
            pulses["channel"].to_numpy(int))


def align(recording: Recording, protocol: Protocol) -> Protocol:
    """
    The protocol with the times at which its pulses were really recorded.

    Phases keep their length and move with the first pulse. A ValueError says
    why a recording does not belong to the protocol.
    """
    if not recording.has_spikes:
        raise ValueError(f"{recording.name} holds no spikes.")
    times, channels = pulse_times(recording)
    planned = [(t, c) for t, group, _, _ in protocol.pulses()
               for c in sorted(group)]
    if len(times) != len(planned):
        raise ValueError(
            f"{recording.name} holds {len(times):,} pulses, but the protocol "
            f"has {len(planned):,}. They do not belong together, or the "
            "recording is incomplete."
        )
    start = 0.0
    trials = protocol.trials
    if planned:
        due = np.array([t for t, _ in planned])
        start = float(times[0] - due[0])
        late = times - start - due
        if np.abs(late).max() > MOST_LATE_S:
            n = int(np.abs(late).argmax())
            raise ValueError(
                f"{recording.name}: a pulse planned for {due[n]:.1f} s came "
                f"{1000 * abs(late[n]):.0f} ms off. That is too far from the "
                "protocol to compare the responses."
            )
        # Pulses of one moment may be listed in any order.
        for moment in np.unique(due):
            here = due == moment
            if sorted(channels[here]) != sorted(
                    c for t, c in planned if t == moment):
                raise ValueError(
                    f"{recording.name}: the pulse at {moment:.1f} s went to "
                    "other electrodes than the protocol says."
                )
        trials = tuple(
            replace(t, time_s=float(
                times[np.argmin(np.abs(due - t.time_s))]))
            for t in protocol.trials
        )
    phases = tuple(
        replace(p, start_s=max(0.0, p.start_s + start), end_s=p.end_s + start)
        for p in protocol.phases
    )
    missing = phases[-1].end_s - (recording.start_s + recording.duration_s)
    if missing > 1:
        raise ValueError(f"{recording.name} ends {missing:.0f} s before the "
                         "protocol does.")
    return replace(protocol, trials=trials, phases=phases)
