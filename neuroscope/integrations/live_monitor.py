"""
Continuous acquisition in the background.

One worker thread opens the source, reads it chunk by chunk and closes it.
The interface only takes snapshots, so a slow page never holds up the device
and a slow device never freezes the page.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from neuroscope.core.recording import Recording, empty_spikes
from neuroscope.integrations.base import LiveSource, StreamChunk, StreamInfo
from neuroscope.visualization.electrode_map import channel_position

ACTIVE = ("connecting", "running", "paused", "reconnecting", "stopping")
MAX_LIVE_WAVEFORMS = 20_000


def _default_source() -> LiveSource:
    from neuroscope.integrations.cortical_labs.cl_adapter import (
        CorticalLabsStream,
    )
    return CorticalLabsStream()


class LiveMonitor:
    """
    Record from a live source.

    Times come from the device clock. Paused stretches and lost connections
    are cut out, and ``events`` notes where. All spikes are kept. Of the
    signal only the latest ``keep_signal_s`` seconds are kept, because 64
    channels at 25 kHz fill about 6 MB every second.
    """

    def __init__(
        self,
        source_factory: Callable[[], LiveSource] = _default_source,
        keep_signal_s: float = 30.0,
        max_retries: int = 3,
        retry_wait_s: float = 1.0,
    ) -> None:
        self.source_factory = source_factory
        self.keep_signal_s = keep_signal_s
        self.max_retries = max_retries
        self.retry_wait_s = retry_wait_s

        self.lock = threading.RLock()
        self.status = "idle"
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self._reset()

    def _reset(self) -> None:
        self.info: StreamInfo | None = None
        self.error: str | None = None
        self.session_id: str | None = None
        self.recorded_s = 0.0
        self.lost_s = 0.0
        self._offset = 0.0
        self._rejoin = True
        self._spikes: list[pd.DataFrame] = []
        self._waveforms: deque[dict[str, Any]] = deque(
            maxlen=MAX_LIVE_WAVEFORMS
        )
        self._signals: deque[np.ndarray] = deque()
        self._signal_samples = 0
        self._events: list[dict[str, Any]] = []

    def start(
        self, source_factory: Callable[[], LiveSource] | None = None
    ) -> None:
        with self.lock:
            if self.status in ACTIVE:
                return
            # A worker that is still closing would write into the new session.
            if self.worker is not None and self.worker.is_alive():
                raise RuntimeError(
                    "The previous connection is still closing. Try again "
                    "in a few seconds."
                )
            if source_factory is not None:
                self.source_factory = source_factory
            self._reset()
            self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.stop_event.clear()
            self.status = "connecting"
            self.worker = threading.Thread(
                target=self._run, name="neuroscope-acquisition", daemon=True
            )
            self.worker.start()

    def pause(self) -> None:
        with self.lock:
            if self.status == "running":
                self.status = "paused"
                self._note("paused")

    def resume(self) -> None:
        with self.lock:
            if self.status == "paused":
                self.status = "running"
                self._rejoin = True

    def stop(self, timeout_s: float = 8.0) -> None:
        with self.lock:
            if self.status not in ACTIVE:
                return
            self.status = "stopping"
            self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=timeout_s)

    def _note(self, event: str) -> None:
        self._events.append({"timestamp_s": self.recorded_s, "event": event})

    def _run(self) -> None:
        failures = 0
        while not self.stop_event.is_set():
            source = None
            received = False
            try:
                source = self.source_factory()
                info = source.open()
                with self.lock:
                    if self.info is not None and (
                        info.channel_ids != self.info.channel_ids
                        or info.sampling_rate_hz != self.info.sampling_rate_hz
                    ):
                        raise RuntimeError(
                            "The device came back with other channels or "
                            "another sampling rate, so the recording ended."
                        )
                    self.info = info
                    self._rejoin = True
                    if self.status in ("connecting", "reconnecting"):
                        self.status = "running"
                for chunk in source.chunks():
                    if self.stop_event.is_set():
                        break
                    if chunk is not None:
                        received = True
                        failures = 0
                        self._add(chunk)
                break
            except (ConnectionError, TimeoutError, OSError) as error:
                failures += 1
                with self.lock:
                    # A first connection that fails is reported at once.
                    first = self.info is None or (
                        not received and self.recorded_s == 0
                    )
                    if first or failures > self.max_retries:
                        self._fail(error)
                        return
                    if self.status != "stopping":
                        self.status = "reconnecting"
                    self.error = str(error)
                    self._note("connection lost")
                self.stop_event.wait(self.retry_wait_s * failures)
            except Exception as error:
                with self.lock:
                    self._fail(error)
                return
            finally:
                if source is not None:
                    try:
                        source.close()
                    except Exception as error:
                        with self.lock:
                            self.error = self.error or (
                                f"Closing the connection failed: {error}"
                            )
        with self.lock:
            if self.status != "error":
                self.status = "stopped"

    def _fail(self, error: Exception) -> None:
        self.error = str(error) or type(error).__name__
        self.status = "error"

    def _add(self, chunk: StreamChunk) -> None:
        with self.lock:
            if self.status == "reconnecting":
                self.status = "running"
            if self.status != "running":
                return
            self.error = None
            if chunk.lost_s > 0:
                self.lost_s += chunk.lost_s
                self._note(f"{chunk.lost_s * 1000:.0f} ms lost")
                self._rejoin = True
            if self._rejoin:
                self._offset = self.recorded_s - chunk.start_s
                self._rejoin = False

            if not chunk.spikes.empty:
                spikes = chunk.spikes.copy()
                spikes["timestamp_s"] += self._offset
                self._spikes.append(spikes)
            for waveform in chunk.waveforms:
                self._waveforms.append({
                    **waveform,
                    "timestamp_s": waveform["timestamp_s"] + self._offset,
                })
            if chunk.signals is not None and len(chunk.signals):
                self._signals.append(
                    np.asarray(chunk.signals, dtype=np.float32)
                )
                self._signal_samples += len(chunk.signals)
                limit = self.keep_signal_s * self.info.sampling_rate_hz
                while (
                    self._signal_samples - len(self._signals[0]) >= limit
                ):
                    self._signal_samples -= len(self._signals.popleft())
            self.recorded_s = (
                self._offset + chunk.start_s + chunk.duration_s
            )

    @property
    def spikes(self) -> pd.DataFrame:
        with self.lock:
            if len(self._spikes) > 1:
                self._spikes = [pd.concat(self._spikes, ignore_index=True)]
            return self._spikes[0] if self._spikes else empty_spikes()

    def duration(self) -> float:
        """Seconds recorded, without pauses."""
        return self.recorded_s

    def recent_signals(
        self, seconds: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Times and values of the latest signal, or None without signals."""
        with self.lock:
            if not self._signals or self.info is None:
                return None
            wanted = int(seconds * self.info.sampling_rate_hz)
            parts: list[np.ndarray] = []
            count = 0
            for part in reversed(self._signals):
                parts.append(part)
                count += len(part)
                if count >= wanted:
                    break
            end, rate = self.recorded_s, self.info.sampling_rate_hz
        values = np.concatenate(parts[::-1])[-wanted:]
        return end - np.arange(len(values), 0, -1) / rate, values

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            info = self.info
            return {
                "status": self.status,
                "spikes": self.spikes.copy(),
                "waveforms": list(self._waveforms),
                "metadata": {} if info is None else {
                    "source": info.source,
                    "origin": info.origin,
                    "sampling_rate_hz": info.sampling_rate_hz,
                    "channel_count": len(info.channel_ids),
                    **info.device,
                },
                "info": info,
                "events": list(self._events),
                "lost_s": self.lost_s,
                "error": self.error,
                "session_id": self.session_id,
                "duration_s": self.recorded_s,
            }

    def to_recording(self) -> Recording:
        """The session so far, for the analysis pages."""
        with self.lock:
            if self.info is None or self.recorded_s <= 0:
                raise ValueError("Nothing has been recorded yet.")
            info = self.info
            signals = (
                np.concatenate(list(self._signals)) if self._signals else None
            )
            start = (
                0.0 if signals is None else
                max(0.0, self.recorded_s
                    - len(signals) / info.sampling_rate_hz)
            )
            warnings = []
            if start > 1 / info.sampling_rate_hz:
                warnings.append(
                    f"The signal covers only the last "
                    f"{self.recorded_s - start:.1f} s. Spikes cover the "
                    "whole recording."
                )
            else:
                start = 0.0
            if self._events:
                warnings.append(
                    "The recording has pauses or lost data. They were cut "
                    "out, so intervals across those points are not real."
                )
            return Recording(
                name=f"Live session {self.session_id}",
                source=info.source,
                origin=info.origin,
                modality=info.modality,
                signals=signals,
                channel_ids=list(info.channel_ids),
                sampling_rate_hz=info.sampling_rate_hz,
                signal_start_s=start,
                units=info.units,
                spikes=self.spikes.sort_values(
                    ["timestamp_s", "channel"], ignore_index=True
                ),
                waveforms=list(self._waveforms),
                events=pd.DataFrame(
                    self._events, columns=["timestamp_s", "event"]
                ),
                stated_duration_s=self.recorded_s,
                device=dict(info.device),
                channel_metadata=info.channel_metadata,
                source_metadata={"session_id": self.session_id},
                warnings=warnings,
            )

    def save_session(self, folder: str = "sessions") -> dict[str, str]:
        """Write spikes, waveforms and metadata, as NeuroScope 4.0 did."""
        with self.lock:
            if self.spikes.empty:
                raise ValueError("No spike data to save.")
            session = self.session_id
            waveforms = list(self._waveforms)
            tables = {
                "spikes": self.spikes.copy(),
                "waveforms": pd.DataFrame({
                    "waveform_id": range(len(waveforms)),
                    "timestamp_s": [w["timestamp_s"] for w in waveforms],
                    "channel": [w["channel"] for w in waveforms],
                    "samples": [
                        ",".join(map(str, w["samples"])) for w in waveforms
                    ],
                }),
            }
            snapshot = self.snapshot()

        os.makedirs(folder, exist_ok=True)
        paths = {}
        for name, table in tables.items():
            paths[name] = os.path.join(folder, f"{session}_{name}.csv")
            table.to_csv(paths[name], index=False)

        paths["metadata"] = os.path.join(folder, f"{session}_metadata.json")
        with open(paths["metadata"], "w", encoding="utf-8") as file:
            json.dump({
                **snapshot["metadata"],
                "session_id": session,
                "duration_s": snapshot["duration_s"],
                "lost_s": snapshot["lost_s"],
                "events": snapshot["events"],
                "total_spikes": len(tables["spikes"]),
                "waveform_count": len(waveforms),
                "recording_status": snapshot["status"],
            }, file, indent=4, ensure_ascii=False, default=str)
        return paths


def calculate_live_channel_rates(
    spikes: pd.DataFrame, window_s: float = 2.0, now_s: float | None = None
) -> pd.DataFrame:
    """Rates of 64 channels over the latest ``window_s`` seconds."""
    if window_s <= 0:
        raise ValueError("window_s must be positive.")
    if spikes is None or spikes.empty:
        return pd.DataFrame(columns=[
            "channel", "row", "col", "spike_count", "firing_rate_hz"
        ])
    latest = float(spikes["timestamp_s"].max()) if now_s is None else now_s
    recent = spikes[spikes["timestamp_s"] >= max(0.0, latest - window_s)]
    counts = recent.groupby("channel").size()

    result = pd.DataFrame({"channel": range(64)})
    result[["row", "col"]] = [
        channel_position(channel) for channel in result["channel"]
    ]
    result["spike_count"] = (
        result["channel"].map(counts).fillna(0).astype(int)
    )
    result["firing_rate_hz"] = result["spike_count"] / window_s
    return result


def detect_live_anomalies(
    spikes: pd.DataFrame, window_s: float = 1.0, now_s: float | None = None
) -> dict[str, Any]:
    """
    Compare the latest window with the ten before it.

    Alerts when the rate is more than 3 standard deviations above their
    mean. At least 3 earlier windows are needed.
    """
    if window_s <= 0:
        raise ValueError("window_s must be positive.")
    if spikes is None or spikes.empty:
        return {
            "status": "insufficient_data", "rate_hz": 0.0,
            "baseline_hz": 0.0, "anomaly": False,
        }
    times = spikes["timestamp_s"].to_numpy(dtype=float)
    latest = float(times.max()) if now_s is None else float(now_s)
    rate = np.count_nonzero(times > latest - window_s) / window_s

    windows = min(10, int((latest - window_s) / window_s + 1e-9))
    if windows < 3:
        return {
            "status": "insufficient_baseline", "rate_hz": rate,
            "baseline_hz": 0.0, "anomaly": False,
        }
    edges = latest - window_s * np.arange(windows + 1, 0, -1)
    baseline = np.histogram(times, bins=edges)[0] / window_s
    threshold = float(baseline.mean() + 3 * baseline.std())
    return {
        "status": "monitoring",
        "rate_hz": rate,
        "baseline_hz": float(baseline.mean()),
        "threshold_hz": threshold,
        "anomaly": bool(rate > threshold and rate > 0),
    }
