"""
Live signals from the Open Ephys GUI.

NeuroScope does not talk to Open Ephys hardware directly. The GUI runs the
device, and its "ZMQ Interface" plugin sends one stream over the network. The
message layout follows the plugin's documentation. The GUI's own web server
says whether it is acquiring.

Tested against a stand-in that sends the documented messages, not against the
GUI or a device.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import MEA, UNKNOWN
from neuroscope.integrations.base import (
    NOT_CONNECTED,
    NOT_INSTALLED,
    READY,
    LiveSource,
    SourceStatus,
    StreamChunk,
    StreamInfo,
    is_installed,
)

SOURCE_NAME = "Open Ephys GUI (ZMQ Interface)"
DATA_PORT = 5556
STATUS_PORT = 37497


def gui_mode(
    host: str = "localhost", port: int = STATUS_PORT, timeout_s: float = 1.0
) -> str | None:
    """IDLE, ACQUIRE or RECORD, or None if no GUI answers."""
    # A local program is asked, so a configured web proxy must not be used.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(
            f"http://{host}:{int(port)}/api/status", timeout=timeout_s
        ) as reply:
            mode = json.load(reply).get("mode")
    except (urllib.error.URLError, OSError, ValueError, AttributeError):
        return None
    return str(mode) if mode else None


def status(host: str = "localhost", port: int = STATUS_PORT) -> SourceStatus:
    if not is_installed("zmq"):
        return SourceStatus(
            NOT_INSTALLED,
            "Live streaming needs one more package: 'pip install pyzmq'. "
            "Recorded files can be opened without it.",
        )
    mode = gui_mode(host, port)
    if mode is None:
        return SourceStatus(
            NOT_CONNECTED,
            f"No Open Ephys GUI answers on {host}. Start the GUI with its "
            "ZMQ Interface plugin. Recorded files can be opened without it.",
        )
    if mode == "IDLE":
        return SourceStatus(
            NOT_CONNECTED,
            "The Open Ephys GUI is running but not acquiring. Press play in "
            "the GUI.",
        )
    return SourceStatus(READY, f"The Open Ephys GUI is in {mode} mode.")


class OpenEphysStream(LiveSource):
    """Assembles single-channel ZMQ messages into multi-channel chunks."""

    title = "Open Ephys GUI"

    def __init__(
        self,
        host: str = "localhost",
        data_port: int = DATA_PORT,
        modality: str = MEA,
        connect_timeout_s: float = 5.0,
    ) -> None:
        self.host = host
        self.data_port = int(data_port)
        self.modality = modality
        self.connect_timeout_s = connect_timeout_s
        self._id = str(uuid.uuid4())
        self._zmq: Any = None
        self._context: Any = None
        self._data: Any = None
        self._beat: Any = None
        self._beat_waiting = False
        self._last_beat = 0.0
        self._waiting: list[tuple[dict, np.ndarray]] = []
        self._rate = 0.0
        self._stream = ""
        self._channels: list[int] = []

    def open(self) -> StreamInfo:
        try:
            import zmq
        except ImportError as error:
            raise ConnectionError(
                "Live streaming needs the pyzmq package: 'pip install pyzmq'."
            ) from error
        self._zmq = zmq
        self._context = zmq.Context()
        self._data = self._context.socket(zmq.SUB)
        self._data.setsockopt(zmq.LINGER, 0)
        self._data.setsockopt(zmq.SUBSCRIBE, b"")
        self._data.connect(f"tcp://{self.host}:{self.data_port}")
        self._open_beat()

        # The channels are only known from the data. A channel seen for the
        # second time means that the first block is complete.
        names: dict[int, str] = {}
        deadline = time.monotonic() + self.connect_timeout_s
        while time.monotonic() < deadline:
            message = self._receive()
            if message is None:
                continue
            content, _ = message
            if not self._stream:
                self._stream = content["stream"]
                self._rate = float(content["sample_rate"])
            if content["stream"] != self._stream:
                continue
            self._waiting.append(message)
            channel = int(content["channel_num"])
            if channel in names:
                break
            names[channel] = str(content.get("channel_name", channel))
        if not names or self._rate <= 0:
            raise ConnectionError(
                f"No signal arrived from {self.host}:{self.data_port}. Check "
                "that the GUI is acquiring and that the ZMQ Interface plugin "
                "uses this port."
            )
        self._channels = sorted(names)
        return StreamInfo(
            source=SOURCE_NAME,
            origin=UNKNOWN,
            modality=self.modality,
            sampling_rate_hz=self._rate,
            channel_ids=self._channels,
            device={"vendor": "Open Ephys GUI", "stream": self._stream},
            channel_metadata=pd.DataFrame({
                "channel": self._channels,
                "name": [names[c] for c in self._channels],
                "role": "recording",
            }),
        )

    def _open_beat(self) -> None:
        zmq = self._zmq
        if self._beat is not None:
            self._beat.close(0)
        self._beat = self._context.socket(zmq.REQ)
        self._beat.setsockopt(zmq.LINGER, 0)
        self._beat.connect(f"tcp://{self.host}:{self.data_port + 1}")
        self._beat_waiting = False

    def _heartbeat(self) -> None:
        """Tell the plugin every 2 s that someone is listening."""
        now = time.monotonic()
        if self._beat_waiting and self._beat.poll(0):
            self._beat.recv()
            self._beat_waiting = False
        if now - self._last_beat < 2:
            return
        # A request without an answer blocks the socket, so replace it.
        if self._beat_waiting:
            self._open_beat()
        self._beat.send_string(json.dumps({
            "application": "NeuroScope", "uuid": self._id,
            "type": "heartbeat",
        }))
        self._beat_waiting = True
        self._last_beat = now

    def _receive(self) -> tuple[dict, np.ndarray] | None:
        self._heartbeat()
        if not self._data.poll(200):
            return None
        parts = self._data.recv_multipart()
        if len(parts) != 3:
            return None
        try:
            header = json.loads(parts[1].decode("utf-8").rstrip("\0"))
            if header.get("type") != "data":
                return None
            content = header["content"]
            samples = np.frombuffer(parts[2], dtype="<f4")
            expected = int(content["num_samples"])
            for key in ("stream", "channel_num", "sample_num", "sample_rate"):
                content[key]
        except (KeyError, TypeError, ValueError):
            return None
        return (content, samples) if len(samples) == expected else None

    def chunks(self) -> Iterator[StreamChunk | None]:
        blocks: dict[int, dict[int, np.ndarray]] = {}
        origin: int | None = None
        expected = 0
        last_data = time.monotonic()

        while True:
            message = (
                self._waiting.pop(0) if self._waiting else self._receive()
            )
            if message is None:
                if time.monotonic() - last_data > 5:
                    raise ConnectionError(
                        "No signal from the Open Ephys GUI for 5 s."
                    )
                yield None
                continue
            content, samples = message
            if content["stream"] != self._stream or not len(samples):
                continue
            last_data = time.monotonic()
            number = int(content["sample_num"])
            if origin is not None and number < expected:
                # Acquisition was restarted and counts from zero again.
                if expected - number > self._rate:
                    raise ConnectionError("Acquisition was restarted.")
                continue
            blocks.setdefault(number, {})[
                int(content["channel_num"])
            ] = samples

            # A block with a missing channel is dropped once a later one is
            # complete.
            block = blocks[number]
            if any(c not in block for c in self._channels):
                continue
            parts = [block[c] for c in self._channels]
            size = min(len(p) for p in parts)
            if origin is None:
                origin = expected = number
            lost = max(0, number - expected)
            yield StreamChunk(
                start_s=(number - origin) / self._rate,
                duration_s=size / self._rate,
                signals=np.column_stack([p[:size] for p in parts]),
                lost_s=lost / self._rate,
            )
            expected = number + size
            blocks = {n: b for n, b in blocks.items() if n > number}

    def close(self) -> None:
        for name in ("_data", "_beat"):
            socket = getattr(self, name)
            if socket is not None:
                socket.close(0)
                setattr(self, name, None)
        if self._context is not None:
            self._context.term()
            self._context = None
