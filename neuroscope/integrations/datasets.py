"""
A catalogue of public datasets, and careful downloads from it.

NeuroScope ships no data. The catalogue (``dataset_catalog.json``) records
where each dataset comes from, its licence and how to cite it. Nothing is
downloaded until the user confirms, and the licence and citation are saved
next to every file.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

CATALOG = Path(__file__).with_name("dataset_catalog.json")
MAX_DOWNLOAD_BYTES = 200 * 1024 ** 2


@dataclass(frozen=True)
class Dataset:
    key: str
    title: str
    source: str
    url: str
    license: str
    citation: str
    modality: str
    sampling_rate: str
    channels: str
    size: str
    commercial_use: bool | None
    notes: str = ""
    sample_url: str | None = None
    sample_bytes: int | None = None

    @property
    def can_download(self) -> bool:
        return self.sample_url is not None


def catalog() -> list[Dataset]:
    entries = json.loads(CATALOG.read_text(encoding="utf-8"))
    return [Dataset(**entry) for entry in entries]


def download_sample(
    dataset: Dataset,
    folder: str | os.PathLike,
    confirmed: bool = False,
    opener: Any = urllib.request.urlopen,
) -> Path:
    """
    Download the one sample file of a dataset.

    ``confirmed`` must be True, which means that the user has seen the size
    and the licence. The file gets a companion ``.source.json``.
    """
    if not confirmed:
        raise PermissionError(
            "Downloads need the user's confirmation of size and licence."
        )
    if dataset.sample_url is None:
        raise ValueError(
            f"{dataset.title} has no single sample file. Get it from "
            f"{dataset.url}."
        )
    if urlparse(dataset.sample_url).scheme != "https":
        raise ValueError("Only https downloads are allowed.")

    target = Path(folder).expanduser() / dataset.key
    target.mkdir(parents=True, exist_ok=True)
    path = target / Path(urlparse(dataset.sample_url).path).name
    partial = path.with_name(path.name + ".part")
    size = 0
    request = urllib.request.Request(
        dataset.sample_url, headers={"User-Agent": "NeuroScope"}
    )
    try:
        with opener(request, timeout=30) as reply, open(
            partial, "wb"
        ) as file:
            while block := reply.read(1 << 16):
                size += len(block)
                if size > MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        "The file is larger than the download limit. Get it "
                        f"from {dataset.url}."
                    )
                file.write(block)
        if size == 0:
            raise ValueError("The download was empty.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)

    path.with_name(path.name + ".source.json").write_text(
        json.dumps({
            "dataset": dataset.title,
            "downloaded_from": dataset.sample_url,
            "dataset_page": dataset.url,
            "license": dataset.license,
            "citation": dataset.citation,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "bytes": size,
        }, indent=2),
        encoding="utf-8",
    )
    return path


def attribution(path: str | os.PathLike) -> dict[str, Any] | None:
    """Source, licence and citation of a downloaded file, if known."""
    side = Path(f"{os.fspath(path)}.source.json")
    if not side.is_file():
        return None
    return json.loads(side.read_text(encoding="utf-8"))
