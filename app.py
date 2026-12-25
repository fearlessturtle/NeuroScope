"""Start NeuroScope: ``python app.py`` or ``streamlit run app.py``."""

import subprocess
import sys
from pathlib import Path


def launch() -> int:
    """Open the app in the browser. Extra arguments go to Streamlit."""
    if sys.version_info < (3, 12):
        print("NeuroScope needs Python 3.12 or newer. This is "
              f"{sys.version.split()[0]}.")
        return 1
    folder = Path(__file__).resolve().parent
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("Streamlit is not installed. Run:\n"
              "    pip install -r requirements.txt")
        return 1
    command = [sys.executable, "-m", "streamlit", "run",
               str(folder / "app.py"), *sys.argv[1:]]
    try:
        # The folder holds .streamlit/config.toml.
        return subprocess.run(command, cwd=folder).returncode
    except KeyboardInterrupt:
        return 0


def _inside_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
    except ImportError:
        return False
    return exists()


if __name__ == "__main__":
    if _inside_streamlit():
        from neuroscope.ui.shell import run
        run()
    else:
        sys.exit(launch())
