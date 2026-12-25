import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from neuroscope.__main__ import main
from neuroscope.core.comparison import (
    cautions,
    compare_bands,
    compare_channel_rates,
    overview,
)
from neuroscope.core.methods import METHODS, REFERENCES, as_markdown
from neuroscope.core.pipeline import AnalysisSettings, run_analysis
from neuroscope.exports import files
from neuroscope.exports.report import figure_images, pdf_report
from neuroscope.integrations.offline import open_numpy, open_table
from neuroscope.integrations.synthetic import synthetic_mea


@pytest.fixture(scope="module")
def result(mea):
    return run_analysis(mea)


def named(data, name):
    file = io.BytesIO(data)
    file.name = name
    return file


def test_array_analysis_is_complete(result):
    assert not result.skipped
    for name in ("channel_quality", "band_power", "firing_rates",
                 "network_bursts", "connectivity", "burst_participation"):
        assert not result.tables[name].empty, name
    assert result.values["Spikes"] == len(result.recording.spikes)


def test_eeg_is_never_analysed_for_spikes(eeg):
    result = run_analysis(eeg)
    assert "spikes" not in result.tables
    assert "Spike analysis" in result.skipped
    assert result.values["Connectivity measure"] == "wPLI"


def test_spike_list_without_signal(spike_recording):
    result = run_analysis(spike_recording)
    assert "Signal and frequency analysis" in result.skipped
    assert result.values["Population rate (Hz)"] == pytest.approx(5.2)


def test_spikes_are_detected_when_the_file_has_none(mea):
    bare = mea.select()
    bare.spikes = bare.spikes.iloc[:0]
    result = run_analysis(bare)
    assert result.values["Spikes"] == pytest.approx(len(mea.spikes), rel=0.05)
    assert "spikes detected" in result.recording.history[-1]


def test_missing_samples_are_reported_not_ignored(eeg):
    broken = eeg.with_signals(eeg.signals.copy(), "copy")
    broken.signals[5, 0] = np.nan
    assert "missing" in run_analysis(broken).skipped[
        "Signal and frequency analysis"
    ]


def test_ground_electrodes_are_left_out(mea):
    recording = mea.select()
    recording.channel_metadata = recording.channel_metadata.copy()
    recording.channel_metadata.loc[0, "role"] = "ground"
    result = run_analysis(recording)
    assert 0 not in result.channels
    assert 0 not in result.tables["connectivity"].index


def test_numpy_round_trip(mea):
    data = files.recording_npz(mea, AnalysisSettings().as_dict())
    back = open_numpy(named(data, "x.npz"))
    np.testing.assert_array_equal(back.signals, mea.signals)
    pd.testing.assert_frame_equal(back.spikes, mea.spikes)
    pd.testing.assert_frame_equal(back.events, mea.events)
    assert back.origin == mea.origin == "synthetic"
    assert back.modality == mea.modality
    assert back.sampling_rate_hz == mea.sampling_rate_hz
    assert back.channel_ids == mea.channel_ids
    assert back.duration_s == mea.duration_s
    assert len(back.channel_metadata) == 16


def test_csv_round_trip(eeg):
    back = open_table(named(files.signals_csv(eeg), "x.csv"))
    np.testing.assert_allclose(back.signals, eeg.signals, rtol=1e-5)
    assert back.channel_ids == eeg.channel_ids
    assert back.sampling_rate_hz == pytest.approx(250)


def test_huge_csv_is_refused(monkeypatch, eeg):
    monkeypatch.setattr(files, "MAX_CSV_VALUES", 10)
    with pytest.raises(ValueError, match="NumPy"):
        files.signals_csv(eeg)


def test_metadata_names_origin_and_settings(mea):
    settings = AnalysisSettings(mains_hz=60)
    facts = json.loads(files.to_json(
        files.metadata(mea, settings.as_dict())
    ))
    for key in ("origin", "data_source", "sampling_rate_hz", "channel_count",
                "duration_s", "units", "disclaimer", "software"):
        assert facts[key], key
    assert facts["analysis_settings"]["mains_hz"] == 60
    assert "Not biological" in facts["origin_note"]


def test_json_has_no_invalid_numbers():
    text = files.to_json({"a": np.nan, "b": np.float32(1), "c": [np.inf]})
    assert json.loads(text) == {"a": None, "b": 1.0, "c": [None]}


def test_spreadsheet_formulas_are_defused():
    table = pd.DataFrame({"reason": ["=1+1", "fine"], "value": [-1, 2]})
    text = files.table_csv(table).decode()
    assert "'=1+1" in text and "\n'-1" not in text and "-1" in text


@pytest.mark.parametrize("name, expected", [
    ("a/b\\c:d.csv", "a_b_c_d.csv"), ("...", "recording"),
    ("../../x", "x"),
])
def test_file_names(name, expected):
    assert files.safe_name(name) == expected


def test_package_holds_everything(result):
    images = figure_images(result, dpi=50)
    assert len(images) == 8
    assert all(v.startswith(b"\x89PNG") for v in images.values())
    report = pdf_report(result)
    assert report.startswith(b"%PDF")
    data = files.bundle(result, images, report)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        assert archive.testzip() is None
        assert json.loads(archive.read("metadata.json"))["origin"] == (
            "synthetic"
        )
        matrix = pd.read_csv(archive.open("tables/connectivity.csv"),
                             index_col=0)
        assert matrix.shape == (16, 16)
    for name in ("report.pdf", "recording.npz", "tables/waveforms.csv",
                 "tables/power_spectrum.csv", "figures/connectivity.png"):
        assert name in names
    json.loads(files.results_json(result))


def test_comparison(mea, eeg):
    other = synthetic_mea(6, 16, rate_hz=8, seed=5)
    rates = compare_channel_rates(mea, other)
    assert rates["difference_hz"].median() > 3
    assert not cautions([mea, mea])
    found = " ".join(cautions([mea, eeg]))
    assert "electrodes" in found and "sampling rates" in found
    bands = compare_bands({"a": mea, "b": other})
    assert set(bands["recording"]) == {"a", "b"}
    assert "Spikes" in overview(mea) and "Spikes" not in overview(eeg)


def test_command_line_report(tmp_path, capsys, eeg):
    source = tmp_path / "own data.csv"
    source.write_bytes(files.signals_csv(eeg))
    arguments = ["report", str(source), str(tmp_path / "missing.csv"),
                 "-o", str(tmp_path / "out"), "--modality", "eeg"]
    assert main(arguments) == 1
    assert "no file" in capsys.readouterr().err
    assert main(arguments[:2] + arguments[3:]) == 0
    # A second run does not overwrite the first.
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == [
        "own_data_neuroscope.pdf", "own_data_neuroscope.zip",
        "own_data_neuroscope_2.pdf", "own_data_neuroscope_2.zip",
    ]


def test_methods_document_is_up_to_date():
    from pathlib import Path
    document = Path(__file__).parents[1] / "docs" / "METHODS.md"
    assert document.read_text(encoding="utf-8") == as_markdown()
    used = {r for m in METHODS.values() for r in m.references}
    assert used == set(REFERENCES)
