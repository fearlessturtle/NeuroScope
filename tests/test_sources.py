"""Files, devices and public datasets, all without hardware or network."""

import io
import json
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import pytest

from neuroscope.integrations import datasets, sources
from neuroscope.integrations.base import (
    LiveSource,
    StreamChunk,
    StreamInfo,
)
from neuroscope.integrations.live_monitor import (
    LiveMonitor,
    detect_live_anomalies,
)
from neuroscope.integrations.offline import open_numpy
from neuroscope.integrations.synthetic import SyntheticStream

RATE = 1000


def write_open_ephys(root, samples, lost=False, rate=30_000):
    """A folder in the layout of Open Ephys GUI 0.6."""
    folder = root / "Record Node 101" / "experiment1" / "recording1"
    stream = folder / "continuous" / "Probe-100.A"
    stream.mkdir(parents=True)
    samples.astype("<i2").tofile(stream / "continuous.dat")
    numbers = np.arange(len(samples), dtype=np.int64) + 500
    if lost:
        numbers[len(samples) // 2:] += 30
    np.save(stream / "sample_numbers.npy", numbers)
    np.save(stream / "timestamps.npy", numbers / rate)
    (folder / "structure.oebin").write_text(json.dumps({
        "GUI version": "0.6.7",
        "continuous": [{
            "folder_name": "Probe-100.A/", "sample_rate": rate,
            "source_processor_name": "Probe", "source_processor_id": 100,
            "stream_name": "A", "num_channels": 3,
            "channels": [
                {"channel_name": "CH1", "bit_volts": 0.195, "units": "uV"},
                {"channel_name": "CH2", "bit_volts": 0.195, "units": "uV"},
                {"channel_name": "ADC1", "bit_volts": 0.00015, "units": "V"},
            ],
        }],
    }))
    return folder


def test_open_ephys_folder_and_zip(tmp_path):
    samples = np.arange(3000).reshape(1000, 3) % 200
    write_open_ephys(tmp_path / "session", samples, lost=True)
    recording = sources.open_file(tmp_path / "session")
    assert recording.channel_count == 2    # the analog input is left out
    np.testing.assert_allclose(
        recording.signals, samples[:, :2] * 0.195, rtol=1e-5
    )
    text = " ".join(recording.warnings)
    assert "30 samples were lost" in text and "analog" in text
    assert recording.origin == "unknown"

    packed = tmp_path / "session.zip"
    with zipfile.ZipFile(packed, "w") as archive:
        for path in (tmp_path / "session").rglob("*"):
            archive.write(path, path.relative_to(tmp_path))
    same = sources.open_file(packed)
    np.testing.assert_array_equal(same.signals, recording.signals)


def test_open_ephys_interrupted_recording(tmp_path):
    folder = write_open_ephys(tmp_path, np.ones((100, 3)))
    data = folder / "continuous" / "Probe-100.A" / "continuous.dat"
    data.write_bytes(data.read_bytes()[:-2])
    recording = sources.open_file(tmp_path)
    assert len(recording.signals) == 99
    assert any("middle of a sample" in w for w in recording.warnings)


def test_open_ephys_folder_cannot_point_outside(tmp_path):
    folder = write_open_ephys(tmp_path, np.ones((100, 3)))
    header = folder / "structure.oebin"
    facts = json.loads(header.read_text())
    facts["continuous"][0]["folder_name"] = "../../../../elsewhere"
    header.write_text(json.dumps(facts))
    with pytest.raises(ValueError, match="outside"):
        sources.open_file(tmp_path)


def test_zip_with_unsafe_path(tmp_path):
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        sources.open_file(tmp_path / "bad.zip")
    (tmp_path / "broken.zip").write_bytes(b"nothing")
    with pytest.raises(ValueError, match="damaged"):
        sources.open_file(tmp_path / "broken.zip")


class FakeGui(threading.Thread):
    """Sends what the ZMQ Interface plugin sends."""

    def __init__(self, zmq, skip=(), blocks=40):
        super().__init__(daemon=True)
        self.zmq, self.skip, self.blocks = zmq, skip, blocks
        self.context = zmq.Context()
        self.data = self.context.socket(zmq.PUB)
        for _ in range(20):    # find two neighbouring free ports
            self.port = self.data.bind_to_random_port("tcp://127.0.0.1")
            self.beat = self.context.socket(zmq.REP)
            try:
                self.beat.bind(f"tcp://127.0.0.1:{self.port + 1}")
                break
            except zmq.ZMQError:
                self.beat.close(0)
                self.data.unbind(f"tcp://127.0.0.1:{self.port}")
        self.beats = []
        self.done = threading.Event()

    def run(self):
        time.sleep(0.2)
        for block in range(self.blocks):
            if self.done.is_set():
                break
            if self.beat.poll(0):
                self.beats.append(json.loads(self.beat.recv()))
                self.beat.send(b"ok")
            for channel in range(2):
                if (block, channel) in self.skip:
                    continue
                header = {
                    "message_num": block, "type": "data", "content": {
                        "stream": "A", "channel_num": channel,
                        "channel_name": f"CH{channel + 1}",
                        "num_samples": 50, "sample_num": 7000 + block * 50,
                        "sample_rate": RATE,
                    },
                    "data_size": 200, "timestamp": 0,
                }
                self.data.send_multipart([
                    b"DATA", json.dumps(header).encode(),
                    np.full(50, block + 1000 * channel, "<f4").tobytes(),
                ])
            time.sleep(0.02)
        self.done.wait(5)
        self.data.close(0)
        self.beat.close(0)
        self.context.term()


def read(source, count):
    info = source.open()
    chunks = []
    for chunk in source.chunks():
        if chunk is not None:
            chunks.append(chunk)
        if len(chunks) >= count:
            break
    return info, chunks


def test_open_ephys_live_stream():
    zmq = pytest.importorskip("zmq")
    from neuroscope.integrations.open_ephys.live import OpenEphysStream
    gui = FakeGui(zmq, skip={(20, 1)})
    gui.start()
    source = OpenEphysStream("127.0.0.1", gui.port)
    try:
        info, chunks = read(source, 25)
    finally:
        source.close()
        gui.done.set()
        gui.join()
    assert info.sampling_rate_hz == RATE and info.channel_ids == [0, 1]
    assert info.origin == "unknown"
    assert gui.beats and gui.beats[0]["type"] == "heartbeat"
    for chunk in chunks:
        assert (chunk.signals[:, 1] - chunk.signals[:, 0] == 1000).all()
    assert sum(c.lost_s for c in chunks) == pytest.approx(0.05)
    starts = np.array([c.start_s for c in chunks])
    assert np.diff(starts).max() == pytest.approx(0.1)


def test_open_ephys_live_without_a_gui():
    pytest.importorskip("zmq")
    from neuroscope.integrations.open_ephys.live import OpenEphysStream
    source = OpenEphysStream("127.0.0.1", 9, connect_timeout_s=0.3)
    with pytest.raises(ConnectionError, match="No signal arrived"):
        source.open()
    source.close()
    source.close()


def test_explore_csv(tmp_path):
    times = 100 + np.arange(500) / 250
    pd.DataFrame({
        "TimeStamp": times, "ch1": np.sin(times), "ch2": np.cos(times),
    }).to_csv(tmp_path / "s_ExG.csv", index=False)
    recording = sources.open_file(tmp_path / "s_ExG.csv")
    assert recording.modality == "eeg"
    assert recording.sampling_rate_hz == pytest.approx(250, rel=0.01)
    assert recording.channel_count == 2


FAKE_BRIDGE = """
import json, sys, time
print(json.dumps({"type": "info", "rate": 250, "channels": 2}), flush=True)
for n in range(20):
    if n == 10:
        continue
    print(json.dumps({"type": "data", "time": n * 0.2,
        "samples": [[n, -n]] * 50}), flush=True)
sys.stdin.read()
"""


def test_explore_live_through_a_stand_in(tmp_path, monkeypatch):
    from neuroscope.integrations.mentalab import explore_live
    bridge = tmp_path / "bridge.py"
    bridge.write_text(FAKE_BRIDGE)
    monkeypatch.setattr(explore_live, "BRIDGE", bridge)
    monkeypatch.delenv(explore_live.PYTHON_SETTING, raising=False)
    source = explore_live.ExploreStream("Explore_TEST")
    try:
        info, chunks = read(source, 15)
    finally:
        source.close()
    assert info.channel_ids == [0, 1]
    assert sum(c.lost_s for c in chunks) == pytest.approx(0.2)
    assert all((c.signals[:, 0] == -c.signals[:, 1]).all() for c in chunks)


def test_explore_failure_is_explained(tmp_path, monkeypatch):
    from neuroscope.integrations.mentalab import explore_live
    bridge = tmp_path / "bridge.py"
    bridge.write_text("import sys; sys.exit('no bluetooth')")
    monkeypatch.setattr(explore_live, "BRIDGE", bridge)
    source = explore_live.ExploreStream("Explore_TEST")
    with pytest.raises(ConnectionError, match="ended"):
        source.open()
    source.close()


def test_cl_simulator_is_labelled_and_never_stimulated(monkeypatch):
    cl = pytest.importorskip("cl")
    from neuroscope.integrations.cortical_labs.cl_adapter import (
        collect_recording,
    )

    def refuse(*args, **kwargs):
        raise AssertionError("NeuroScope must not stimulate")

    monkeypatch.setattr(cl.Neurons, "stim", refuse)
    recording = collect_recording(1.0)
    assert recording.origin == "simulated" and not recording.is_real
    assert recording.sampling_rate_hz == 25_000
    assert recording.signals.shape[1] == 64
    assert recording.duration_s == pytest.approx(1.0, abs=0.15)
    roles = recording.channel_metadata.set_index("channel")["role"]
    assert roles[0] == "ground" and roles[4] == "reference"


def test_missing_sdk_is_reported_not_raised(monkeypatch):
    from neuroscope.integrations.cortical_labs import cl_adapter
    monkeypatch.setattr(cl_adapter, "is_installed", lambda name: False)
    found = cl_adapter.status()
    assert not found.usable and found.state == "not installed"


def test_every_source_has_a_status():
    found = sources.source_statuses()
    assert set(found) == {"Cortical Labs", "Open Ephys", "Explorepy",
                          "Offline files", "Synthetic"}
    assert all(s.message for s in found.values())


def wait_for(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out")


class Scripted(LiveSource):
    """Sends numbered chunks, and fails where it is told to."""

    opened = 0

    def __init__(self, fail_at=None, fail_opens=0):
        self.fail_at, self.fail_opens = fail_at, fail_opens

    def open(self):
        type(self).opened += 1
        if type(self).opened <= self.fail_opens:
            raise ConnectionError("device not found")
        return StreamInfo("test", "synthetic", "mea", RATE, [0, 1])

    def close(self):
        pass

    def chunks(self):
        for n in range(20):
            if type(self).opened == 1 and n == self.fail_at:
                raise ConnectionError("cable unplugged")
            yield StreamChunk(
                n * 0.1, 0.1, np.full((100, 2), n, float),
                pd.DataFrame({"timestamp_s": [n * 0.1], "channel": [1]}),
            )


@pytest.fixture(autouse=True)
def reset_script():
    Scripted.opened = 0


def test_connection_loss_is_bridged_and_noted():
    monitor = LiveMonitor(lambda: Scripted(fail_at=5), retry_wait_s=0.01)
    monitor.start()
    wait_for(lambda: monitor.status == "stopped")
    recording = monitor.to_recording()
    assert Scripted.opened == 2
    assert recording.duration_s == pytest.approx(2.5)
    assert recording.spikes["timestamp_s"].is_monotonic_increasing
    assert "connection lost" in recording.events["event"].tolist()
    assert any("cut out" in w for w in recording.warnings)
    assert len(recording.signals) == 2500


def test_absent_device_is_an_error_at_once():
    monitor = LiveMonitor(lambda: Scripted(fail_opens=99), retry_wait_s=5)
    monitor.start()
    wait_for(lambda: monitor.status == "error", 2)
    assert "device not found" in monitor.snapshot()["error"]
    with pytest.raises(ValueError, match="Nothing"):
        monitor.to_recording()


def test_pause_stop_and_save(tmp_path):
    monitor = LiveMonitor(
        lambda: SyntheticStream(0.05, channels=4, duration_s=4.0,
                                rate_hz=30), keep_signal_s=0.5,
    )
    monitor.start()
    wait_for(lambda: monitor.duration() > 0.8)
    monitor.pause()
    held = monitor.duration()
    time.sleep(0.2)
    assert monitor.duration() == held
    monitor.resume()
    wait_for(lambda: monitor.duration() > held + 0.2)
    monitor.stop()
    assert monitor.status == "stopped"
    times, values = monitor.recent_signals(0.1)
    assert len(times) == len(values) == 2500
    recording = monitor.to_recording()
    assert recording.origin == "synthetic"
    assert len(recording.signals) / 25_000 < 0.7
    assert any("only the last" in w for w in recording.warnings)
    saved = monitor.save_session(str(tmp_path))
    assert len(pd.read_csv(saved["spikes"])) == len(recording.spikes)
    with open(saved["metadata"], encoding="utf-8") as file:
        assert json.load(file)["origin"] == "synthetic"


def test_live_alert():
    steady = pd.DataFrame({"timestamp_s": np.arange(0, 20, 0.1),
                           "channel": 0})
    assert not detect_live_anomalies(steady)["anomaly"]
    burst = pd.DataFrame({"timestamp_s": np.linspace(19.5, 19.9, 200),
                          "channel": 0})
    assert detect_live_anomalies(pd.concat([steady, burst]))["anomaly"]


def test_numpy_arrays(tmp_path):
    path = tmp_path / "x.npy"
    np.save(path, np.zeros((4, 100)))
    with pytest.raises(ValueError, match="sampling rate"):
        open_numpy(path)
    assert open_numpy(path, 100).signals.shape == (100, 4)
    np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        open_numpy(path, 100)


def write_edf(path, rate=100, seconds=10):
    def field(value, size):
        return str(value).ljust(size).encode("ascii")

    signals = 2
    header = (
        field(0, 8) + field("X", 80) + field("X", 80)
        + field("01.01.24", 8) + field("00.00.00", 8)
        + field(256 * (signals + 1), 8) + field("", 44) + field(seconds, 8)
        + field(1, 8) + field(signals, 4)
    )
    for value, size in (
        (("Fp1", "Fp2"), 16), (("", ""), 80), (("uV", "mV"), 8),
        ((-100, -1), 8), ((100, 1), 8), ((-32768,) * 2, 8),
        ((32767,) * 2, 8), (("", ""), 80), ((rate, rate), 8), (("", ""), 32),
    ):
        header += b"".join(field(v, size) for v in value)
    t = np.arange(rate * seconds) / rate
    wave = np.sin(2 * np.pi * 3 * t)
    with open(path, "wb") as file:
        file.write(header)
        for _ in range(seconds):
            first = _ * rate
            for _signal in range(2):
                part = wave[first:first + rate]
                file.write(np.round(part * 16000).astype("<i2").tobytes())
    return wave


def test_edf_units_become_microvolts(tmp_path):
    wave = write_edf(tmp_path / "x.edf")
    recording = sources.open_file(tmp_path / "x.edf")
    assert recording.sampling_rate_hz == 100
    assert recording.units == "uV"
    np.testing.assert_allclose(
        recording.channel_signal(recording.channel_ids[0]),
        wave * 16000 * 200 / 65535, atol=0.01,
    )
    ratio = recording.signals[:, 1].std() / recording.signals[:, 0].std()
    assert ratio == pytest.approx(10, rel=0.01)


def test_unknown_and_missing_files(tmp_path):
    (tmp_path / "x.doc").write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        sources.open_file(tmp_path / "x.doc")
    with pytest.raises(ValueError, match="no file"):
        sources.open_file(tmp_path / "nothing.csv")


def test_catalogue_states_licence_and_source():
    entries = datasets.catalog()
    assert len(entries) >= 5
    for entry in entries:
        assert entry.license and entry.citation
        assert entry.url.startswith("https://")


def test_download_needs_consent_and_keeps_attribution(tmp_path):
    entry = next(d for d in datasets.catalog() if d.can_download)

    def opener(request, timeout):
        assert request.headers == {"User-agent": "NeuroScope"}
        return io.BytesIO(b"data")

    with pytest.raises(PermissionError):
        datasets.download_sample(entry, tmp_path, opener=opener)
    assert not list(tmp_path.iterdir())
    path = datasets.download_sample(entry, tmp_path, True, opener)
    assert path.read_bytes() == b"data"
    assert datasets.attribution(path)["license"] == entry.license


def test_oversized_download_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "MAX_DOWNLOAD_BYTES", 10)
    entry = next(d for d in datasets.catalog() if d.can_download)
    with pytest.raises(ValueError, match="larger"):
        datasets.download_sample(
            entry, tmp_path, True, lambda r, timeout: io.BytesIO(b"x" * 99)
        )
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
