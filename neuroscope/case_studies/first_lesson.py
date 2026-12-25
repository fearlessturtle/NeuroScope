"""
The lesson that the app shows before you start one: the default of ``Lesson``.

Repeat it with ``python -m neuroscope lesson``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from neuroscope.core.teaching import Played

FILE = Path(__file__).with_name("first_lesson.json")


@cache
def played() -> Played:
    return Played.from_json(FILE.read_text("utf-8"))
