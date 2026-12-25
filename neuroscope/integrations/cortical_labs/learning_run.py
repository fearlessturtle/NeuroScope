"""
Runs programs of the Neural Learning Lab in the simulator of cl-sdk.

It starts the very program that NeuroScope hands out (``learning.program``),
with the simulated learning culture in place of the random spikes of cl-sdk.
The program runs in its own process, so that it cannot disturb a live
recording. **It ends before the first pulse unless ``cl.is_simulator()`` is
True.**
"""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from neuroscope.core.recording import Recording
from neuroscope.integrations.cortical_labs.experiment import (
    ROOT,
    simulator_available,
)
from neuroscope.integrations.cortical_labs.recording_file import (
    open_cl1_file,
)
from neuroscope.learning.culture import CultureSettings
from neuroscope.learning.program import as_script
from neuroscope.learning.protocol import Protocol

SOURCE = "neuroscope.integrations.cortical_labs.learning_source:LearningSource"


def record_in_simulator(
    protocol: Protocol, culture: CultureSettings, seed: int, title: str,
    keep: Path | None = None, timeout_s: float = 900,
) -> Recording:
    """
    One simulated culture goes through the protocol by way of the CL API.

    Returns what the .h5 file of cl-sdk holds. ``keep`` also saves that file.
    """
    if not simulator_available():
        raise ValueError(
            "The Cortical Labs SDK is not installed. Run 'pip install "
            "cl-sdk', or use NeuroScope's own simulation."
        )
    culture.check()
    environment = {
        **os.environ,
        "CL_SDK_ACCELERATED_TIME": "1", "CL_SDK_VISUALISATION": "0",
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])
        ),
    }
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "program.py"
        program.write_text(as_script(protocol, title), encoding="utf-8")
        config = json.dumps({"seed": seed, **asdict(culture)})
        try:
            done = subprocess.run(
                [sys.executable, "-m", __name__, str(program), folder, config],
                env=environment, cwd=folder, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError(
                "The simulator took too long. Try a shorter protocol."
            ) from error
        files = list(Path(folder).glob("*.h5"))
        if done.returncode or len(files) != 1:
            lines = [x for x in done.stderr.splitlines() if x.strip()]
            reason = lines[-1] if lines else "no message"
            raise ValueError(f"The simulator run failed. {reason}")
        if keep is not None:
            keep.write_bytes(files[0].read_bytes())
        recording = open_cl1_file(files[0], load_signal=False)
    recording.name = f"{title}, {protocol.group}, culture {seed}"
    return recording


def _worker(program: str, folder: str, config: str) -> None:
    """Runs in the separate process."""
    import cl

    if cl.is_simulator() is not True:
        raise SystemExit("This computer is connected to a CL1. NeuroScope "
                         "never stimulates living neurons.")
    cl.sim.set_simulator_data_source(SOURCE, config=json.loads(config))
    try:
        runpy.run_path(program)["main"](folder)
    finally:
        cl.sim.clear_simulator_data_source()


if __name__ == "__main__":
    _worker(*sys.argv[1:4])
