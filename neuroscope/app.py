"""
The NeuroScope app.

Start it with ``python app.py`` from the project folder. ``streamlit run
app.py`` and ``streamlit run neuroscope/app.py`` work as well.
"""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:    # needed when Streamlit runs this file directly
    sys.path.insert(0, ROOT)

from neuroscope.ui.shell import run  # noqa: E402

if __name__ == "__main__":
    run()
