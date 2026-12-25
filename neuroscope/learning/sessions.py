"""Sessions: what was done, what came out, and what earlier ones showed."""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger("neuroscope.learning")

FORMAT = 1
MAX_FILE_BYTES = 60_000_000


@dataclass(frozen=True)
class Session:
    """
    One experiment with its settings and results.

    ``settings``, ``culture``, ``cultures`` and ``seed`` are all it takes to
    repeat a simulated session exactly. Spikes are therefore not stored.
    """

    key: str
    experiment: str
    created_utc: str
    origin: str                # as in core.recording
    source: str
    settings: dict[str, Any]
    culture: dict[str, Any]
    cultures: int
    seed: int
    verdict: str
    statement: str
    numbers: dict[str, Any]
    caution: str
    tests: pd.DataFrame
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    software: str = ""
    note: str = ""

    def to_json(self) -> str:
        data = {
            "neuroscope_session": FORMAT,
            **{n: getattr(self, n) for n in _PLAIN},
            "tests": _pack(self.tests),
            "tables": {n: _pack(t) for n, t in self.tables.items()},
        }
        return json.dumps(data, allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str | bytes) -> "Session":
        try:
            data = json.loads(text)
            if data["neuroscope_session"] != FORMAT:
                raise ValueError
            if not re.fullmatch(r"[\w-]{1,80}", str(data["key"])):
                raise ValueError
            plain = {n: _KINDS[n](data[n]) for n in _PLAIN}
            return cls(
                **plain, tests=_unpack(data["tests"]),
                tables={str(n): _unpack(t) for n, t in data["tables"].items()},
            )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                "This is not a session of the Neural Learning Lab."
            ) from error


_KINDS: dict[str, type] = {
    "key": str, "experiment": str, "created_utc": str, "origin": str,
    "source": str, "settings": dict, "culture": dict, "cultures": int,
    "seed": int, "verdict": str, "statement": str, "numbers": dict,
    "caution": str, "software": str, "note": str,
}
_PLAIN = tuple(_KINDS)


def _pack(table: pd.DataFrame) -> dict[str, Any]:
    def plain(value: Any) -> Any:
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float):
            return float(f"{value:.6g}") if math.isfinite(value) else None
        return value

    return {"columns": list(map(str, table.columns)), "data": [
        [plain(v) for v in row]
        for row in table.itertuples(index=False, name=None)
    ]}


def _unpack(data: dict[str, Any]) -> pd.DataFrame:
    table = pd.DataFrame(data["data"], columns=data["columns"])
    for name in table.columns:
        # A column that is empty in every row was a number that is missing.
        if table[name].isna().all():
            table[name] = table[name].astype(float)
    return table


def default_folder() -> Path:
    """Where sessions are kept. NEUROSCOPE_HOME moves it."""
    home = os.environ.get("NEUROSCOPE_HOME", "").strip()
    return (Path(home) if home else Path.home() / ".neuroscope") / "sessions"


class History:
    """Sessions in memory and, with a folder, on disk. Newest first."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self.problems: list[str] = []
        self._found: dict[str, Session] = {}
        for path in sorted(folder.glob("*.json")) if (
            folder is not None and folder.is_dir()
        ) else ():
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    raise ValueError("The file is too large.")
                session = Session.from_json(path.read_bytes())
                self._found[session.key] = session
            except (OSError, ValueError) as error:
                log.warning("%s was skipped: %s", path.name, error)
                self.problems.append(path.name)

    def all(self) -> list[Session]:
        return sorted(self._found.values(), key=lambda s: s.key, reverse=True)

    def get(self, key: str) -> Session | None:
        return self._found.get(key)

    def of(self, experiment: str) -> list[Session]:
        return [s for s in self.all() if s.experiment == experiment]

    def add(self, session: Session) -> None:
        self._found[session.key] = session
        if self.folder is None:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            # A crash while writing must not leave half a file.
            part = self.folder / f"{session.key}.part"
            part.write_text(session.to_json(), encoding="utf-8")
            part.replace(self.folder / f"{session.key}.json")
        except OSError as error:
            log.warning("The session was not saved: %s", error)
            raise ValueError(
                f"The session could not be saved in {self.folder}. It stays "
                "available until you close the app."
            ) from error

    def remove(self, key: str) -> None:
        session = self._found.pop(key, None)
        if session is not None and self.folder is not None:
            (self.folder / f"{key}.json").unlink(missing_ok=True)


def overview(sessions: list[Session]) -> pd.DataFrame:
    """One row for each session, with its main comparison."""
    rows = []
    for s in sessions:
        main = s.tests.iloc[0]
        rows.append({
            "session": s.key, "experiment": s.experiment,
            "created_utc": s.created_utc, "origin": s.origin,
            "cultures": s.cultures, "seed": s.seed, "result": s.verdict,
            "main comparison": main["comparison"],
            "difference": main["difference"], "low": main["low"],
            "high": main["high"], "effect_size": main["effect_size"],
            "p_corrected": main["p_corrected"],
        })
    return pd.DataFrame(rows)


def differing_settings(sessions: list[Session]) -> pd.DataFrame:
    """Settings that are not the same in all of the given sessions."""
    rows = {}
    for s in sessions:
        rows[s.key] = {
            **s.settings, **{f"culture: {k}": v for k, v in s.culture.items()},
            "cultures": s.cultures, "seed": s.seed, "origin": s.origin,
        }
    table = pd.DataFrame(rows)
    different = table.apply(lambda r: r.astype(str).nunique() > 1, axis=1)
    return table[different].astype(str)


def table_text(table: pd.DataFrame) -> str:
    out = io.StringIO()
    table.to_csv(out, index=False)
    return out.getvalue()
