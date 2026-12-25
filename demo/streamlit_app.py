"""
Entry point of the public online demo.

The demo runs the same app in demo mode: it generates data and shows the
finished case study, but does not reach devices, files on the server or the
network. See docs/DEMO.md.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("NEUROSCOPE_DEMO", "1")

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from neuroscope.ui.shell import run  # noqa: E402

run()
