"""
Case study: does alpha power rise when people close their eyes?

It normally does, so the study also checks that NeuroScope finds a known
effect in real recordings. The choices below were fixed before looking at
the results: which people, electrodes, band, reference and test.

The recordings are not part of NeuroScope. ``eyes_results.json`` holds only
values derived from them, with their source and licence.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from neuroscope.core.frequency import (
    BANDS,
    band_power,
    power_spectral_density,
)
from neuroscope.core.recording import RECORDED, Recording
from neuroscope.core.signal_processing import common_reference
from neuroscope.integrations.edf import open_edf

RESULTS = Path(__file__).with_name("eyes_results.json")

# PhysioNet's copy on AWS Open Data has the same files and checksums.
BASE_URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"
PERSON_BYTES = 2_600_000
MAX_PEOPLE = 109
DATASET = {
    "title": "EEG Motor Movement/Imagery Dataset 1.0.0",
    "page": "https://physionet.org/content/eegmmidb/1.0.0/",
    "doi": "https://doi.org/10.13026/C28G6P",
    "license": "Open Data Commons Attribution License 1.0 (ODC-By 1.0)",
    "license_url": "https://opendatacommons.org/licenses/by/1-0/",
    "citation": [
        "Schalk G. EEG Motor Movement/Imagery Dataset (version 1.0.0). "
        "PhysioNet, 2009. https://doi.org/10.13026/C28G6P",
        "Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR. "
        "BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. "
        "IEEE Transactions on Biomedical Engineering 51(6):1034-1043, 2004.",
        "Pollard et al. PhysioNet as a global platform for biomedical "
        "research. Nature Health, 2026. "
        "https://doi.org/10.1038/s44360-026-00096-z",
    ],
}
RUNS = {"open": "R01", "closed": "R02"}

PEOPLE = 30
ELECTRODES = ("O1", "Oz", "O2")
RESOLUTION_HZ = 0.5
MAX_HZ = 45.0


def measure(eyes_open: Recording, eyes_closed: Recording) -> dict[str, Any]:
    """
    Compare two recordings of one person.

    Uses the average of all electrodes as reference and Welch spectra.
    Changes are in decibels: 10 log10 of closed over open. +3 dB is about
    twice the power.
    """
    spectra, names = {}, None
    for state, recording in (("open", eyes_open), ("closed", eyes_closed)):
        found = _names(recording)
        if names is not None and found != names:
            raise ValueError("The two recordings have different electrodes.")
        names = found
        if recording.missing_samples:
            raise ValueError(f"{recording.name} has missing samples.")
        signals = common_reference(recording.signals, "mean")
        frequencies, power = power_spectral_density(
            signals, recording.sampling_rate_hz, RESOLUTION_HZ
        )
        spectra[state] = power
    if eyes_open.sampling_rate_hz != eyes_closed.sampling_rate_hz:
        raise ValueError("The two recordings have different sampling rates.")
    absent = [e for e in ELECTRODES if e not in names]
    if absent:
        raise ValueError(f"Electrodes not found: {', '.join(absent)}")

    bands = {
        state: band_power(frequencies, power, names, BANDS)
        .pivot(index="channel", columns="band", values="power")
        .loc[names, list(BANDS)]
        for state, power in spectra.items()
    }
    change = 10 * np.log10(bands["closed"] / bands["open"])
    shown = frequencies <= MAX_HZ
    back = [names.index(e) for e in ELECTRODES]
    return {
        "electrodes": names,
        "band_change_db": change.loc[list(ELECTRODES)].mean().to_dict(),
        "alpha_change_db": change["Alpha"].to_dict(),
        "frequencies_hz": frequencies[shown],
        "spectrum_open": spectra["open"][shown][:, back].mean(axis=1),
        "spectrum_closed": spectra["closed"][shown][:, back].mean(axis=1),
    }


def _names(recording: Recording) -> list[str]:
    table = recording.channel_metadata
    if table is None or "name" not in table:
        raise ValueError(f"{recording.name} does not name its electrodes.")
    return [str(name) for name in table["name"]]


def summarise(people: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Results over people, who are the independent observations.

    The one planned test is a two-sided Wilcoxon signed-rank test of the
    alpha change at the chosen electrodes. The interval for the median comes
    from 10,000 bootstrap samples of people. Other bands have no test.
    """
    if len(people) < 6:
        raise ValueError("At least 6 people are needed for the test.")
    bands = pd.DataFrame(
        {name: p["band_change_db"] for name, p in people.items()}
    ).T
    alpha = bands["Alpha"].to_numpy()
    random = np.random.default_rng(0)
    medians = np.median(
        random.choice(alpha, (10_000, len(alpha))), axis=1
    )
    test = stats.wilcoxon(alpha)
    first = next(iter(people.values()))
    names = first["electrodes"]
    maps = np.array([
        [p["alpha_change_db"][name] for name in names]
        for p in people.values()
    ])

    def typical(state: str) -> list[float]:
        # The median of logarithms, so that no single person dominates.
        values = np.array([p[f"spectrum_{state}"] for p in people.values()])
        floor = np.finfo(float).tiny
        return np.median(
            10 * np.log10(np.maximum(values, floor)), axis=0
        ).round(3).tolist()

    return {
        "people": len(people),
        "rose": int((alpha > 0).sum()),
        "median_db": float(np.median(alpha)),
        "low_db": float(np.percentile(medians, 2.5)),
        "high_db": float(np.percentile(medians, 97.5)),
        "smallest_db": float(alpha.min()),
        "largest_db": float(alpha.max()),
        "p_value": float(test.pvalue),
        "band_median_db": bands.median().round(3).to_dict(),
        "person_db": bands.round(3).T.to_dict(),
        "electrode_db": dict(zip(names, np.median(maps, 0).round(3).tolist())),
        "frequencies_hz": np.asarray(first["frequencies_hz"]).tolist(),
        "spectrum_open_db": typical("open"),
        "spectrum_closed_db": typical("closed"),
    }


def file_names(person: int) -> dict[str, str]:
    if not 1 <= person <= MAX_PEOPLE:
        raise ValueError(f"The dataset has people 1 to {MAX_PEOPLE}.")
    name = f"S{person:03d}"
    return {state: f"{name}/{name}{run}.edf" for state, run in RUNS.items()}


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "NeuroScope"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return reply.read(20_000_000)


def download(
    people: list[int], folder: str | os.PathLike, confirmed: bool = False,
    fetch: Callable[[str], bytes] = _fetch,
) -> None:
    """
    Get both baseline runs of some people. Files already there are kept.

    ``confirmed`` means that the user has seen the size and the licence. Each
    file must match the checksum that PhysioNet publishes.
    """
    if not confirmed:
        raise PermissionError("Downloads need the user's confirmation.")
    folder = Path(folder).expanduser()
    wanted = [n for p in people for n in file_names(p).values()]
    try:
        sums = dict(
            line.split(maxsplit=1)[::-1] for line in
            fetch(f"{BASE_URL}/SHA256SUMS.txt").decode().splitlines()
            if line.strip()
        )
        for name in wanted:
            path = folder / name
            if path.is_file() and _sum(path.read_bytes()) == sums.get(name):
                continue
            data = fetch(f"{BASE_URL}/{name}")
            if _sum(data) != sums.get(name):
                raise ValueError(f"{name} does not match its checksum.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    except OSError as error:
        raise ValueError(f"The download failed: {error}") from error
    (folder / "SOURCE.json").write_text(
        json.dumps(DATASET, indent=2), encoding="utf-8"
    )


def _sum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(person: int, folder: str | os.PathLike) -> dict[str, Recording]:
    """Both recordings of a person, labelled with their source."""
    result = {}
    for state, name in file_names(person).items():
        recording = open_edf(Path(folder).expanduser() / name,
                             max_signal_s=600)
        recording.name = f"Person {person}, eyes {state}"
        recording.origin = RECORDED
        recording.source = "PhysioNet EEG Motor Movement/Imagery Dataset"
        recording.source_metadata["dataset"] = DATASET
        result[state] = recording
    return result


def run(people: list[int], folder: str | os.PathLike) -> dict[str, Any]:
    """The whole study, from files that were downloaded before."""
    found = {}
    for person in people:
        pair = load(person, folder)
        found[f"S{person:03d}"] = measure(pair["open"], pair["closed"])
    return summarise(found)


def published() -> dict[str, Any]:
    """The results that come with NeuroScope."""
    return json.loads(RESULTS.read_text(encoding="utf-8"))["results"]


def save(results: dict[str, Any], path: str | os.PathLike) -> None:
    Path(path).write_text(json.dumps({
        "about": "Values derived from the dataset below. Made with "
                 "'python -m neuroscope case-study'. No recording is included.",
        "dataset": DATASET,
        "method": {
            "electrodes": list(ELECTRODES), "reference": "common average",
            "band_hz": list(BANDS["Alpha"]), "resolution_hz": RESOLUTION_HZ,
        },
        "results": results,
    }, indent=1), encoding="utf-8")


_ROWS = {
    "FP": 0.92, "AF": 0.72, "F": 0.49, "FC": 0.25, "FT": 0.25, "C": 0.0,
    "T": 0.0, "CP": -0.25, "TP": -0.25, "P": -0.49, "PO": -0.72, "O": -0.92,
    "I": -1.1,
}
_SIDEWAYS = {0: 0.0, 1: 0.22, 2: 0.44, 3: 0.67, 4: 0.92, 5: 1.12}


def head_position(name: str) -> tuple[float, float]:
    """
    Schematic place of a 10-10 electrode seen from above, nose up.

    Odd numbers are on the left. The scale is only for drawing.
    """
    letters = name.rstrip("0123456789").upper()
    digits = name[len(letters):]
    if letters.endswith("Z") and letters[:-1] in _ROWS:
        letters = letters[:-1]
    if letters not in _ROWS:
        raise ValueError(f"{name} is not a known electrode position.")
    y = _ROWS[letters]
    number = int(digits) if digits else 0
    width = np.sqrt(max(0.0, 1 - y ** 2))
    if letters in ("FP", "O") and number:
        x = 0.32
    else:
        x = _SIDEWAYS[(number + 1) // 2] * width
    return (-x if number % 2 else x), y
