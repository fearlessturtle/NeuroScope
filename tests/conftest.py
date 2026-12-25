"""Shared helpers. Every recording here is synthetic. No hardware is used."""

import pandas as pd
import pytest

from neuroscope.core.recording import MEA, SYNTHETIC, Recording
from neuroscope.integrations.synthetic import synthetic_eeg, synthetic_mea


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    """Sessions of the learning lab must not end up in the real folder."""
    monkeypatch.setenv("NEUROSCOPE_HOME", str(tmp_path / "home"))


@pytest.fixture
def spikes():
    """
    Ten seconds of synthetic spikes. Channels 1 and 2 always fire together,
    and channel 8 fires at other times.
    """
    rows = [(i * 0.5, channel) for i in range(21) for channel in (1, 2)]
    rows += [(0.25 + i, 8) for i in range(10)]
    return pd.DataFrame(rows, columns=["timestamp_s", "channel"])


@pytest.fixture
def spike_recording(spikes):
    return Recording(
        name="Spike list", source="test", origin=SYNTHETIC, modality=MEA,
        spikes=spikes, stated_duration_s=10.0,
    )


@pytest.fixture(scope="session")
def mea():
    return synthetic_mea(6, 16, stimulus_interval_s=0.7)


@pytest.fixture(scope="session")
def eeg():
    return synthetic_eeg(60, lag_ms=20)


@pytest.fixture
def open_page():
    """Draw one page of the real app with recordings in the session."""
    from streamlit.testing.v1 import AppTest

    def _open(page, *recordings):
        app = AppTest.from_string(
            f"from neuroscope.ui.shell import run\nrun({page!r})",
            default_timeout=60,
        )
        if recordings:
            app.session_state["library"] = dict(enumerate(recordings, 1))
            app.session_state["next_key"] = len(recordings) + 1
        app.run()
        return app

    return _open
