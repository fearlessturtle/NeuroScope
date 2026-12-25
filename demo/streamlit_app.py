"""Entry point of the public online demo."""

import os
import sys
from pathlib import Path

os.environ.setdefault("NEUROSCOPE_DEMO", "1")

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from neuroscope.ui.shell import run  # noqa: E402

run()
