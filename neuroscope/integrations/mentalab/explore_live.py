"""
Live EEG and other surface signals from Mentalab Explore Pro.

Explorepy 4 supports Explore Pro only. It runs in a separate process (see
``explore_bridge``), by default with the same Python. Set the environment
variable NEUROSCOPE_EXPLOREPY_PYTHON to the Python of another environment to
keep its fixed package versions away from NeuroScope.

Tested with explorepy's own file replay, not with a device.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import EEG, RECORDED, UNKNOWN
from neuroscope.integrations.base import (
    NOT_CONNECTED,
    NOT_INSTALLED,
    LiveSource,
    SourceStatus,
    StreamChunk,
    StreamInfo,
    is_installed,
)

SOURCE_NAME = "Mentalab Explore (explorepy)"
PYTHON_SETTING = "NEUROSCOPE_EXPLOREPY_PYTHON"
BRIDGE = Path(__file__).with_name("explore_bridge.py")


def status() -> SourceStatus:
    other = os.environ.get(PYTHON_SETTING)
    if other:
        if shutil.which(other) is None:
            return SourceStatus(
                NOT_INSTALLED,
                f"{PYTHON_SETTING} does not point to a Python program.",
            )
    elif not is_installed("explorepy"):
        return SourceStatus(
            NOT_INSTALLED,
            "Explorepy is not installed. It is only needed for a live "
            "connection to an Explore Pro. Explore CSV files can be opened "
            "without it.",
        )
    return SourceStatus(
        NOT_CONNECTED,
        "Explorepy is set up. Switch on the Explore Pro and enter its name "
        "to connect.",
    )


class ExploreStream(LiveSource):
    """Reads the bridge process and groups samples into chunks."""

    title = "Mentalab Explore Pro"

    def __init__(
        self,
        device_name: str,
        interface: str = "ble",
        replay_file: str | None = None,
        chunk_s: float = 0.2,
        connect_timeout_s: float = 40.0,
    ) -> None:
        if not device_name.strip():
            raise ValueError("Enter the device name, such as Explore_XXXX.")
        self.device_name = device_name.strip()
        self.interface = interface
        self.replay_file = replay_file
        self.chunk_s = chunk_s
        self.connect_timeout_s = connect_timeout_s
        self._process: subprocess.Popen | None = None
        self._messages: queue.Queue[dict | None] = queue.Queue()
        self._log: deque[str] = deque(maxlen=20)
        self._rate = 0.0

    def open(self) -> StreamInfo:
        command = [
            os.environ.get(PYTHON_SETTING) or sys.executable,
            str(BRIDGE), f"--device={self.device_name}",
            f"--interface={self.interface}",
        ]
        if self.replay_file:
            command.append(f"--file={self.replay_file}")
        self._messages = queue.Queue()
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8",
            )
        except OSError as error:
            raise ConnectionError(
                f"Explorepy could not be started: {error}"
            ) from error
        for work in (self._read_messages, self._read_log):
            threading.Thread(
                target=work, args=(self._process,), daemon=True
            ).start()

        deadline = time.monotonic() + self.connect_timeout_s
        while True:
            message = self._next(max(0.0, deadline - time.monotonic()))
            if message is None:
                raise ConnectionError(
                    f"{self.device_name} did not answer. Check that it is "
                    "switched on, charged and not connected elsewhere."
                )
            if message["type"] == "info":
                break
        self._rate = float(message["rate"])
        channels = int(message["channels"])
        return StreamInfo(
            source=SOURCE_NAME,
            origin=UNKNOWN if self.replay_file else RECORDED,
            modality=EEG,
            sampling_rate_hz=self._rate,
            channel_ids=list(range(channels)),
            device={
                "vendor": "Mentalab", "name": self.device_name,
                **message.get("device", {}),
            },
            channel_metadata=pd.DataFrame({
                "channel": range(channels),
                "name": [f"ch{c + 1}" for c in range(channels)],
                "role": "recording",
            }),
        )

    def _read_messages(self, process: subprocess.Popen) -> None:
        for line in process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and "type" in message:
                self._messages.put(message)
        self._messages.put(None)

    def _read_log(self, process: subprocess.Popen) -> None:
        for line in process.stderr:
            self._log.append(line.rstrip())

    def _next(self, timeout_s: float) -> dict[str, Any] | None:
        """The next message, or None if none came in time."""
        try:
            message = self._messages.get(timeout=max(timeout_s, 0.001))
        except queue.Empty:
            return None
        if message is None:
            detail = self._log[-1] if self._log else "no message"
            raise ConnectionError(f"Explorepy ended ({detail}).")
        if message["type"] == "error":
            raise ConnectionError(message["message"])
        return message

    def chunks(self) -> Iterator[StreamChunk | None]:
        size = max(1, int(round(self.chunk_s * self._rate)))
        waiting: list[np.ndarray] = []
        sent = held = 0
        last_time: float | None = None
        last_data = time.monotonic()

        while True:
            message = self._next(0.5)
            if message is None:
                if time.monotonic() - last_data > 10:
                    raise ConnectionError(
                        "No signal from the device for 10 s."
                    )
                yield None
                continue
            if message["type"] != "data" or not message["samples"]:
                continue
            last_data = time.monotonic()
            samples = np.asarray(message["samples"], dtype=np.float32)
            now = float(message["time"])

            # Each packet has one time. A long step means lost packets.
            lost = 0
            if last_time is not None:
                step = (now - last_time) * self._rate
                if step > len(samples) + 0.1 * self._rate:
                    lost = int(round(step)) - len(samples)
            last_time = now
            if lost and waiting:
                yield self._chunk(waiting, sent, 0)
                sent += held
                waiting, held = [], 0
            sent += lost
            waiting.append(samples)
            held += len(samples)
            if held >= size or lost:
                yield self._chunk(waiting, sent, lost)
                sent += held
                waiting, held = [], 0

    def _chunk(
        self, parts: list[np.ndarray], sent: int, lost: int
    ) -> StreamChunk:
        signals = np.concatenate(parts)
        return StreamChunk(
            start_s=sent / self._rate,
            duration_s=len(signals) / self._rate,
            signals=signals,
            lost_s=lost / self._rate,
        )

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.close()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait(timeout=5)
