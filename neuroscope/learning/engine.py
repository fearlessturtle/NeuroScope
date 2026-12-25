"""
The Neural Learning Engine: from settings to a session.

    session = run("habituation", cultures=10, seed=1)
    print(session.statement)

Every culture goes through the whole protocol by itself: baseline, stimuli,
rests and tests. Its spikes become responses, the responses become one table
for each measure, and only then are the cultures compared.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from neuroscope import __version__
from neuroscope.core.recording import MEA, SYNTHETIC, Recording
from neuroscope.integrations.cortical_labs.layout import (
    CHANNEL_COUNT,
    channel_table,
)
from neuroscope.learning.behavior import tasks
from neuroscope.learning.culture import CultureSettings, LearningCulture
from neuroscope.learning.experiments import OPEN_LOOP, Experiment, Findings, Run
from neuroscope.learning.experiments.base import (
    check_settings,
    settings_from,
)
from neuroscope.learning.protocol import Protocol
from neuroscope.learning.responses import extract
from neuroscope.learning.sessions import Session
from neuroscope.learning.stimuli import USABLE

log = logging.getLogger("neuroscope.learning")

SOURCE = "NeuroScope learning culture"
NETWORK = "NeuroScope learning network"
PULSE = "stimulation pulse"
EXPERIMENTS: dict[str, Experiment | tasks.Task] = {
    "pattern": OPEN_LOOP["pattern"],
    "associative": OPEN_LOOP["associative"],
    "habituation": OPEN_LOOP["habituation"],
    "reward": tasks.REWARD,
    "synchronization": OPEN_LOOP["synchronization"],
    "retention": OPEN_LOOP["retention"],
}
MOST_SPIKES = 12_000_000
Progress = Callable[[float], None]


def simulate(protocol: Protocol, culture: CultureSettings, seed: int
             ) -> Recording:
    """One simulated culture goes through a protocol."""
    protocol.check()
    model = LearningCulture(culture, seed)
    parts = []
    for time, channels, current, _ in protocol.pulses():
        parts.append(model.advance(time))
        model.stimulate(channels, current, time)
    parts.append(model.advance(protocol.duration_s))
    spikes = pd.DataFrame({
        "timestamp_s": np.concatenate([t for t, _ in parts]),
        "channel": np.concatenate([c for _, c in parts]),
    })
    return Recording(
        name=f"Learning lab, {protocol.group}, culture {seed}",
        source=SOURCE, origin=SYNTHETIC, modality=MEA,
        channel_ids=list(range(CHANNEL_COUNT)), sampling_rate_hz=25_000.0,
        spikes=spikes, events=events_of(protocol),
        stated_duration_s=protocol.duration_s,
        device={"model": SOURCE}, channel_metadata=channel_table(),
        source_metadata={"culture": asdict(culture), "seed": seed,
                         "group": protocol.group},
        history=[f"learning lab protocol, {protocol.group}"],
    )


def events_of(protocol: Protocol) -> pd.DataFrame:
    return pd.DataFrame(
        [(t, PULSE, " ".join(map(str, c)))
         for t, c, _, _ in protocol.pulses()],
        columns=["timestamp_s", "event", "electrodes"],
    ).astype({"timestamp_s": float})


def culture_seed(seed: int, number: int) -> int:
    """The same culture number has the same seed in every group: twins."""
    return seed * 1000 + number


def prepare(key: str, settings: Any | None) -> tuple[Any, Any]:
    if key not in EXPERIMENTS:
        raise ValueError(f"There is no experiment called {key!r}.")
    experiment = EXPERIMENTS[key]
    settings = settings if settings is not None else experiment.settings()
    if not isinstance(settings, experiment.settings):
        raise ValueError("The settings belong to another experiment.")
    return experiment, check_settings(settings)


def run(
    key: str, settings: Any | None = None, cultures: int = 10, seed: int = 1,
    culture: CultureSettings | None = None,
    progress: Progress = lambda share: None,
) -> Session:
    """Run an experiment on simulated cultures and compare the groups."""
    experiment, settings = prepare(key, settings)
    if not 2 <= cultures <= 40:
        raise ValueError("Use 2 to 40 cultures in each group.")
    if not 0 <= seed <= 1_000_000:
        raise ValueError("The seed must be between 0 and 1,000,000.")
    log.info("%s: %d cultures for each group, seed %d", key, cultures, seed)
    if key == "reward":
        tables, _ = tasks.play(settings, cultures, seed, progress)
        found = tasks.conclude(tables, settings)
        return _session(key, settings, {}, cultures, seed, found, tables,
                        SYNTHETIC, NETWORK)

    culture = (culture or CultureSettings()).check()
    protocols = experiment.protocols(settings, seed)
    expected = sum(p.duration_s for p in protocols.values()) * cultures * (
        CHANNEL_COUNT * (culture.rate_hz + culture.bursts_per_minute / 40))
    if expected > MOST_SPIKES:
        raise ValueError(
            "This is a lot of activity to simulate. Use fewer cultures, "
            "shorter parts or a lower rate."
        )
    collected: dict[str, list[pd.DataFrame]] = {}
    total, done = len(protocols) * cultures, 0
    for group, protocol in protocols.items():
        for number in range(cultures):
            recording = simulate(protocol, culture, culture_seed(seed, number))
            _collect(collected, experiment, settings, Run(
                group, number, protocol, recording,
                extract(recording, protocol),
            ))
            done += 1
            progress(done / total)
    tables = {n: pd.concat(t, ignore_index=True) for n, t in collected.items()}
    found = experiment.conclude(tables, settings, True)
    return _session(key, settings, asdict(culture), cultures, seed, found,
                    tables, SYNTHETIC, SOURCE)


def _collect(collected: dict[str, list[pd.DataFrame]], experiment: Experiment,
             settings: Any, run_: Run) -> None:
    for name, table in experiment.measure(run_, settings).items():
        if len(table):
            collected.setdefault(name, []).append(
                table.assign(group=run_.group, culture=run_.culture))


def analyse(key: str, settings: Any, runs: list[tuple[Protocol, Recording]],
            seed: int = 1) -> Session:
    """
    The same analysis for recordings that were made elsewhere.

    Each pair is one culture. Cultures of the two groups are different ones,
    so they are compared as independent groups. ``seed`` is the one that the
    protocols were made with.
    """
    experiment, settings = prepare(key, settings)
    if key == "reward":
        raise ValueError("Closed-loop tasks cannot be repeated from a list of "
                         "stimuli.")
    if not runs:
        raise ValueError("Add at least one recording.")
    origins = {r.origin for _, r in runs}
    if len(origins) > 1 or len({r.source for _, r in runs}) > 1:
        raise ValueError("The recordings come from different sources, for "
                         "example from living and from simulated cultures. "
                         "They cannot be put into one comparison.")
    collected: dict[str, list[pd.DataFrame]] = {}
    numbers: dict[str, int] = {}
    for protocol, recording in runs:
        number = numbers.get(protocol.group, 0)
        numbers[protocol.group] = number + 1
        _collect(collected, experiment, settings, Run(
            protocol.group, number, protocol, recording,
            extract(recording, protocol),
        ))
    if "treated" not in numbers:
        raise ValueError("At least one recording of the treated group is "
                         "needed.")
    tables = {n: pd.concat(t, ignore_index=True) for n, t in collected.items()}
    found = experiment.conclude(tables, settings, False)
    return _session(key, settings, {}, max(numbers.values()), seed, found, tables,
                    origins.pop(), runs[0][1].source)


def _session(key: str, settings: Any, culture: dict[str, Any], cultures: int,
             seed: int, found: Findings, tables: dict[str, pd.DataFrame],
             origin: str, source: str) -> Session:
    now = datetime.now(timezone.utc)
    log.info("%s: %s", key, found.verdict)
    return Session(
        key=f"{now:%Y%m%d-%H%M%S-%f}-{key}", experiment=key,
        created_utc=now.isoformat(timespec="seconds"), origin=origin,
        source=source, settings=asdict(settings), culture=culture,
        cultures=cultures, seed=seed, verdict=found.verdict,
        statement=found.statement, numbers=found.numbers,
        caution=found.caution, tests=found.tests, tables=tables,
        software=f"NeuroScope {__version__}",
    )


def settings_of(session: Session) -> Any:
    return settings_from(EXPERIMENTS[session.experiment].settings,
                         session.settings)


def can_repeat(session: Session) -> bool:
    """True for NeuroScope's own cultures, which only need their settings."""
    return session.source in (SOURCE, NETWORK)


def _simulated(session: Session) -> Any:
    if not can_repeat(session):
        raise ValueError("Only sessions of NeuroScope's own cultures can be "
                         "repeated from their settings.")
    return settings_of(session)


def protocols_of(session: Session) -> dict[str, Protocol]:
    """What the cultures of a session went through. Empty for a closed loop."""
    if session.experiment == "reward":
        return {}
    return EXPERIMENTS[session.experiment].protocols(
        settings_of(session), session.seed)


def repeat(session: Session, progress: Progress = lambda share: None
           ) -> Session:
    """Run a saved session again. It gives the same numbers."""
    return run(session.experiment, _simulated(session), session.cultures,
               session.seed,
               CultureSettings(**session.culture) if session.culture else None,
               progress)


def example(session: Session, group: str = "treated", number: int = 0
            ) -> tuple[Protocol, Recording]:
    """One culture of a saved session with all its spikes, made again."""
    _simulated(session)
    if session.experiment == "reward":
        raise ValueError("The task has its own replay.")
    protocol = protocols_of(session)[group]
    return protocol, simulate(
        protocol, CultureSettings(**session.culture),
        culture_seed(session.seed, number))


def replay(session: Session) -> dict[str, object]:
    """The first network of a closed-loop session, at its start and end."""
    return tasks.play(_simulated(session), session.cultures, session.seed,
                      conditions=(tasks.FULL,))[1]
