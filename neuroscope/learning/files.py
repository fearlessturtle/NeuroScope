"""Everything about a session in one zip, and saved sessions back from a file."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from typing import Any

from neuroscope.core.methods import DISCLAIMER
from neuroscope.exports.files import (
    recording_npz,
    safe_name,
    table_csv,
    to_json,
)
from neuroscope.learning import engine
from neuroscope.learning.metrics import DEFINITIONS
from neuroscope.learning.program import as_script, program_name
from neuroscope.learning.sessions import MAX_FILE_BYTES, Session

README = """NeuroScope, Neural Learning Lab

session.json      the whole session. NeuroScope can open it again.
settings.json     settings, seed, origin, result and measures in words
tests.csv         comparisons between the groups, one culture as the unit
tables/           measures of every trial, phase and culture
protocols/        what one culture went through, for each group
programs/         the same protocols as programs for the CL API
example/          spikes of the first culture of each group, if included

{origin}
{disclaimer}
"""


def settings_json(session: Session) -> dict[str, Any]:
    """What is needed to read or repeat a session, in plain values."""
    return {
        "session": session.key, "experiment": session.experiment,
        "created_utc": session.created_utc, "software": session.software,
        "origin": session.origin, "source": session.source,
        "settings": session.settings, "culture": session.culture,
        "cultures_per_group": session.cultures, "seed": session.seed,
        "result": session.verdict, "statement": session.statement,
        "caution": session.caution, "numbers": session.numbers,
        "note": session.note,
        "measures": {n: d.text for n, d in DEFINITIONS.items()},
        "disclaimer": DISCLAIMER,
    }


def session_zip(
    session: Session, spikes: bool = True,
    progress: Callable[[float], None] = lambda share: None,
) -> bytes:
    """
    Tables, tests, settings, protocols and programs of a session.

    Spikes are not kept with a session. For a simulated one, those of the
    first culture of each group are made again from the settings.
    """
    protocols = engine.protocols_of(session)
    origin = ("The spikes come from a simulation, not from living cells."
              if session.origin in ("synthetic", "simulated") else
              f"Origin of the recordings: {session.origin}.")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", README.format(
            origin=origin, disclaimer=DISCLAIMER))
        archive.writestr("session.json", session.to_json())
        archive.writestr("settings.json", to_json(settings_json(session)))
        archive.writestr("tests.csv", table_csv(session.tests))
        for name, table in session.tables.items():
            archive.writestr(f"tables/{safe_name(name)}.csv", table_csv(table))
        title = engine.EXPERIMENTS[session.experiment].title
        for n, (group, protocol) in enumerate(protocols.items()):
            archive.writestr(f"protocols/{group}.json", protocol.to_json())
            archive.writestr(
                f"programs/{program_name(session.experiment, protocol)}",
                as_script(protocol, title))
            if spikes and engine.can_repeat(session):
                _, recording = engine.example(session, group)
                archive.writestr(f"example/{group}.npz",
                                 recording_npz(recording))
            progress((n + 1) / len(protocols))
    return buffer.getvalue()


def open_session(data: bytes) -> Session:
    """A session from its .json, or from the zip of ``session_zip``."""
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("The file is too large for a session.")
    if data[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                # A small zip can unpack to a very large file.
                if archive.getinfo("session.json").file_size > MAX_FILE_BYTES:
                    raise ValueError("The file is too large for a session.")
                data = archive.read("session.json")
        except (zipfile.BadZipFile, KeyError) as error:
            raise ValueError(
                "This is not a session of the Neural Learning Lab."
            ) from error
    session = Session.from_json(data)
    if session.experiment not in engine.EXPERIMENTS or session.tests.empty:
        raise ValueError("This is not a session of the Neural Learning Lab.")
    engine.settings_of(session)
    return session
