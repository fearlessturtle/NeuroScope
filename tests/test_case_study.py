"""The eyes open against eyes closed case study. No recordings are needed."""

import json

import numpy as np
import pandas as pd
import pytest

from neuroscope.case_studies import eyes
from neuroscope.core.recording import EEG, RECORDED, Recording


def recording(alpha_uv: float, seed: int = 0, rate: float = 160.0,
              names=("O1", "Oz", "O2", "Cz")) -> Recording:
    """Channels with a 10 Hz wave of a known size, plus noise."""
    random = np.random.default_rng(seed)
    time_s = np.arange(int(60 * rate)) / rate
    wave = np.sin(2 * np.pi * 10 * time_s)[:, None]
    signals = random.normal(0, 5, (len(time_s), len(names)))
    signals[:, :3] += alpha_uv * wave
    return Recording(
        name="test", source="test", origin=RECORDED, modality=EEG,
        signals=signals, sampling_rate_hz=rate, units="uV",
        channel_ids=list(range(len(names))),
        channel_metadata=pd.DataFrame({
            "channel": range(len(names)), "name": names,
        }),
    )


def test_a_known_rise_is_measured_in_decibels():
    found = eyes.measure(recording(10.0, 1), recording(100.0, 2))
    # Ten times the amplitude is a hundred times the power, which is 20 dB.
    assert found["band_change_db"]["Alpha"] == pytest.approx(19, abs=1.5)
    assert abs(found["band_change_db"]["Beta"]) < 2


def test_no_change_is_reported_as_no_change():
    found = eyes.measure(recording(10.0, 3), recording(10.0, 3))
    assert found["band_change_db"]["Alpha"] == pytest.approx(0, abs=0.01)


def test_mismatched_recordings_are_refused():
    with pytest.raises(ValueError, match="different electrodes"):
        eyes.measure(recording(10.0), recording(10.0, names=("O1", "Oz",
                                                             "O2", "Fz")))
    with pytest.raises(ValueError, match="different sampling rates"):
        eyes.measure(recording(10.0), recording(10.0, rate=200.0))
    with pytest.raises(ValueError, match="Electrodes not found"):
        eyes.measure(*[recording(10.0, names=("A1", "A2", "A3", "A4"))] * 2)


def test_missing_samples_are_refused():
    broken = recording(10.0)
    broken.signals[5:9, 0] = np.nan
    with pytest.raises(ValueError, match="missing samples"):
        eyes.measure(broken, recording(10.0))


def test_the_summary_reports_the_test_and_the_spread():
    people = {
        f"S{n:03d}": eyes.measure(recording(10.0, n), recording(30.0, 100 + n))
        for n in range(1, 9)
    }
    found = eyes.summarise(people)
    assert found["people"] == 8 and found["rose"] == 8
    assert found["median_db"] == pytest.approx(9.5, abs=1.5)
    assert found["low_db"] <= found["median_db"] <= found["high_db"]
    assert found["p_value"] < 0.01
    assert set(found["person_db"]) == set(people)
    assert len(found["frequencies_hz"]) == len(found["spectrum_open_db"])


def test_too_few_people_for_a_test():
    with pytest.raises(ValueError, match="At least 6"):
        eyes.summarise({"S001": eyes.measure(recording(10.0),
                                             recording(20.0))})


def test_the_published_result_is_complete_and_says_where_it_comes_from():
    saved = json.loads(eyes.RESULTS.read_text(encoding="utf-8"))
    assert saved["dataset"]["license"].startswith("Open Data Commons")
    assert "physionet.org" in saved["dataset"]["page"]
    assert len(saved["dataset"]["citation"]) >= 2
    found = saved["results"]
    assert found["people"] == eyes.PEOPLE == len(found["person_db"])
    assert found["rose"] <= found["people"]
    assert found["low_db"] <= found["median_db"] <= found["high_db"]
    assert set(found["electrode_db"]) >= set(eyes.ELECTRODES)
    assert eyes.published() == found


def test_the_published_result_shows_the_known_effect():
    found = eyes.published()
    assert found["median_db"] > 3            # at least twice the power
    assert found["p_value"] < 0.001
    back = [found["electrode_db"][e] for e in eyes.ELECTRODES]
    middle = found["electrode_db"]["Cz"]
    assert min(back) > middle                # largest at the back


def test_electrode_places_are_sane():
    found = eyes.published()["electrode_db"]
    places = {name: eyes.head_position(name) for name in found}
    assert len(set(places.values())) == len(places)
    assert all(abs(x) <= 1.2 and abs(y) <= 1.2 for x, y in places.values())
    assert places["Oz"][1] < places["Cz"][1] < places["Fpz"][1]
    assert places["O1"][0] < 0 < places["O2"][0]
    assert places["Cz"] == (0.0, 0.0)
    with pytest.raises(ValueError, match="not a known electrode"):
        eyes.head_position("Q9")


def test_the_file_names_follow_the_dataset():
    assert eyes.file_names(7) == {
        "open": "S007/S007R01.edf", "closed": "S007/S007R02.edf",
    }
    with pytest.raises(ValueError, match="1 to 109"):
        eyes.file_names(200)


def test_nothing_is_downloaded_without_confirmation(tmp_path):
    with pytest.raises(PermissionError):
        eyes.download([1], tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_download_is_checked_against_its_checksum(tmp_path):
    import hashlib

    data = b"not an EDF file"
    digest = hashlib.sha256(data).hexdigest()
    names = eyes.file_names(1)

    def fetch(url: str) -> bytes:
        assert url.startswith("https://")
        if url.endswith("SHA256SUMS.txt"):
            return "\n".join(
                f"{digest}  {name}" for name in names.values()
            ).encode()
        return data

    eyes.download([1], tmp_path, confirmed=True, fetch=fetch)
    assert (tmp_path / names["open"]).read_bytes() == data
    source = json.loads((tmp_path / "SOURCE.json").read_text())
    assert source["license"] == eyes.DATASET["license"]

    def wrong(url: str) -> bytes:
        return b"other" if not url.endswith(".txt") else fetch(url)

    (tmp_path / names["open"]).unlink()
    with pytest.raises(ValueError, match="checksum"):
        eyes.download([1], tmp_path, confirmed=True, fetch=wrong)
