"""Figures as PNG and a report as PDF, drawn with matplotlib."""

from __future__ import annotations

import io
import textwrap
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from neuroscope import __version__
from neuroscope.core.methods import DISCLAIMER
from neuroscope.core.pipeline import AnalysisResult
from neuroscope.core.recording import MODALITIES, ORIGINS

INK, MUTED, GRID = "#15202E", "#5B6777", "#DDE3EA"
BLUE, ORANGE = "#1F6FCC", "#C9510F"
STATUS = {"Good": "#0B7A1C", "Check": "#A86A00", "Poor": "#B62324"}
AMOUNT = LinearSegmentedColormap.from_list(
    "amount", ["#F4F8FD", "#6AABF1", "#0E3D7E"]
)
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#1F6FCC", "#F2F2F2", "#C23B3A"]
)


def _axes(title: str, x: str, y: str, size=(8, 4)) -> tuple[Figure, object]:
    # Figure instead of pyplot, which is not safe in threads.
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    axes = figure.subplots()
    axes.set_title(title, loc="left", color=INK, fontsize=12)
    axes.set_xlabel(x, color=MUTED)
    axes.set_ylabel(y, color=MUTED)
    axes.tick_params(colors=MUTED, labelsize=8)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(GRID)
    axes.set_axisbelow(True)
    return figure, axes


def _legend(axes: object) -> None:
    """Above the plot at the right, where it covers no data."""
    axes.legend(frameon=False, fontsize=8, ncols=3, loc="lower right",
                bbox_to_anchor=(1, 1))


def _footer(figure: Figure, result: AnalysisResult) -> Figure:
    """Every figure names its recording and origin, also when it is alone."""
    name = result.recording.name
    name = name if len(name) <= 60 else name[:57] + "..."
    figure.supxlabel(
        f"{name}   |   {result.recording.origin.upper()} data   |   "
        f"NeuroScope {__version__}".replace("$", r"\$"),
        fontsize=7, color=MUTED, x=0.01, ha="left",
    )
    return figure


def _signal(result: AnalysisResult) -> Figure:
    recording = result.recording
    if not recording.has_signals:
        raise ValueError
    channels = result.channels[:8]
    count = int(min(len(recording.signals), 2 * recording.sampling_rate_hz))
    times = recording.times()[:count]
    data = np.column_stack([
        recording.channel_signal(c)[:count] for c in channels
    ])
    step = max(np.nanpercentile(data, 99.9) - np.nanpercentile(data, 0.1),
               1e-9)
    figure, axes = _axes(
        f"First {count / recording.sampling_rate_hz:.3g} s of "
        f"{len(channels)} channels", "Time (s)",
        f"Channel (spacing {step:.3g} {recording.units})",
    )
    for row in range(len(channels)):
        axes.plot(times, data[:, row] - row * step, color=BLUE, lw=0.5,
                  rasterized=True)
    axes.set_yticks([-r * step for r in range(len(channels))],
                    [str(c) for c in channels])
    axes.margins(x=0)
    return figure


def _spectrum(result: AnalysisResult) -> Figure:
    if result.spectrum is None:
        raise ValueError
    frequencies, power = result.spectrum
    keep = frequencies > 0
    middle = np.median(power[keep], axis=1)
    low, high = np.percentile(power[keep], [10, 90], axis=1)
    figure, axes = _axes(
        "Power spectrum over channels", "Frequency (Hz)",
        f"{result.recording.units}²/Hz",
    )
    axes.fill_between(frequencies[keep], low, high, color=BLUE, alpha=0.2,
                      lw=0, label="10th to 90th percentile of channels")
    axes.plot(frequencies[keep], middle, color=BLUE, lw=1.2, label="Median")
    if (middle > 0).any():
        axes.set_yscale("log")
    axes.set_xscale("log")
    axes.grid(color=GRID, lw=0.6)
    _legend(axes)
    return figure


def _bands(result: AnalysisResult) -> Figure:
    table = result.tables["band_power"]
    if table.empty:
        raise ValueError
    share = table.groupby("band", sort=False)["relative_power"].median()
    figure, axes = _axes("Median share of power in each band", "",
                         "Share of band total (%)")
    bars = axes.bar(share.index, share * 100, color=BLUE, width=0.6)
    axes.bar_label(bars, fmt="%.0f%%", fontsize=8, color=INK)
    return figure


def _quality(result: AnalysisResult) -> Figure:
    table = result.tables["channel_quality"]
    figure, axes = _axes(
        "Noise level by channel", "Channel",
        f"Noise level ({result.recording.units})",
    )
    for verdict, color in STATUS.items():
        part = table[table["quality"] == verdict]
        if len(part):
            axes.bar(part["channel"], part["noise_level"], color=color,
                     label=f"{verdict} ({len(part)})")
    _legend(axes)
    return figure


def _raster(result: AnalysisResult) -> Figure:
    spikes = result.tables["spikes"]
    figure, axes = _axes("Spike raster", "Time (s)", "Channel")
    axes.scatter(spikes["timestamp_s"], spikes["channel"], s=5, marker="|",
                 lw=0.6, color=BLUE, rasterized=True)
    bursts = result.tables.get("network_bursts", pd.DataFrame())
    for number, burst in enumerate(bursts.head(500).itertuples()):
        axes.axvspan(burst.start_s, burst.end_s, color=ORANGE, alpha=0.25,
                     lw=0, label="Network burst" if number == 0 else None)
    if len(bursts):
        _legend(axes)
    return figure


def _rates(result: AnalysisResult) -> Figure:
    table = result.tables["firing_rates"]
    figure, axes = _axes("Firing rate by channel", "Channel", "Rate (Hz)")
    axes.bar(table["channel"], table["mean_rate_hz"], color=BLUE)
    return figure


def _intervals(result: AnalysisResult) -> Figure:
    values = result.tables["inter_spike_intervals"]["isi_ms"]
    values = values[values > 0]
    if len(values) < 2 or values.min() == values.max():
        raise ValueError
    figure, axes = _axes("Inter-spike intervals", "Interval (ms)", "Count")
    axes.hist(values, np.geomspace(values.min(), values.max(), 50),
              color=BLUE)
    axes.set_xscale("log")
    return figure


def _connectivity(result: AnalysisResult) -> Figure:
    table = result.tables["connectivity"]
    values = table.to_numpy(float).copy()
    np.fill_diagonal(values, np.nan)
    measure = result.values["Connectivity measure"]
    figure, axes = _axes(f"Connectivity ({measure})", "Channel", "Channel",
                         (6.5, 5.5))
    image = axes.imshow(values, cmap=SIGNED, vmin=-1, vmax=1)
    ticks = np.arange(0, len(table), max(1, len(table) // 8))
    axes.set_xticks(ticks, table.index[ticks])
    axes.set_yticks(ticks, table.index[ticks])
    figure.colorbar(image, ax=axes, shrink=0.8)
    return figure


FIGURES: dict[str, Callable[[AnalysisResult], Figure]] = {
    "signal": _signal,
    "channel_quality": _quality,
    "power_spectrum": _spectrum,
    "band_power": _bands,
    "spike_raster": _raster,
    "firing_rates": _rates,
    "inter_spike_intervals": _intervals,
    "connectivity": _connectivity,
}


def _figures(result: AnalysisResult) -> Iterator[tuple[str, Figure]]:
    for name, draw in FIGURES.items():
        try:
            figure = draw(result)
        except (KeyError, ValueError):
            continue    # this recording has no such result
        yield name, _footer(figure, result)


def figure_images(result: AnalysisResult, dpi: int = 200) -> dict[str, bytes]:
    """Every figure that this recording allows, as PNG."""
    images = {}
    for name, figure in _figures(result):
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=dpi)
        images[name] = buffer.getvalue()
    return images


def _text(value: object) -> str:
    if isinstance(value, float):
        return "not available" if not np.isfinite(value) else f"{value:,.4g}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _text_pages(result: AnalysisResult) -> Iterator[Figure]:
    recording = result.recording
    facts = {
        "Source": recording.source,
        "Origin": f"{recording.origin.upper()}. {ORIGINS[recording.origin]}",
        "Electrodes": MODALITIES[recording.modality],
        "Duration": f"{recording.duration_s:.3f} s" + (
            " (first to last spike)" if recording.duration_is_estimated
            else ""
        ),
        "Channels": f"{recording.channel_count} "
                    f"({len(result.channels)} analysed)",
        "Sampling rate": (
            f"{recording.sampling_rate_hz:,.6g} Hz"
            if recording.sampling_rate_hz else "not stated"
        ),
        "Units": recording.units,
        "Processing": "; ".join(recording.history) or "none",
    }
    blocks = [
        ("Recording", facts),
        ("Results", {k: _text(v) for k, v in result.values.items()}),
    ]
    if result.skipped:
        blocks.append(("Not analysed", result.skipped))
    if recording.warnings:
        blocks.append(("Notes on the data", {
            str(n + 1): w for n, w in enumerate(recording.warnings)
        }))
    blocks.append(("Settings", {
        k.replace("_", " "): "automatic" if v is None else str(v)
        for k, v in result.settings.as_dict().items()
    }))

    lines: list[tuple[str, str, str]] = []
    for heading, rows in blocks:
        lines.append(("head", heading, ""))
        for label, value in rows.items():
            wrapped = textwrap.wrap(str(value), 70) or [""]
            lines.append(("row", str(label), wrapped[0]))
            lines += [("row", "", more) for more in wrapped[1:]]
        lines.append(("gap", "", ""))
    lines += [("note", part, "") for part in textwrap.wrap(DISCLAIMER, 108)]

    page, y = None, 0.0
    for kind, left, right in lines:
        if page is None or y < 0.07:
            if page is not None:
                yield page
            page, y = Figure(figsize=(8.27, 11.69), facecolor="white"), 0.94
            if kind == "head" and left == "Recording":
                page.text(0.08, y, "NeuroScope report", fontsize=20,
                          color=INK, weight="bold")
                page.text(0.08, y - 0.03, textwrap.shorten(
                    recording.name, 80, placeholder="..."
                ), fontsize=11, color=MUTED, parse_math=False)
                y -= 0.075
        if kind == "head":
            page.text(0.08, y, left, fontsize=12, color=BLUE, weight="bold")
            y -= 0.024
        elif kind == "row":
            page.text(0.08, y, left, fontsize=9, color=MUTED,
                      parse_math=False)
            page.text(0.36, y, right, fontsize=9, color=INK,
                      parse_math=False)
            y -= 0.0165
        elif kind == "note":
            page.text(0.08, y, left, fontsize=8, color=MUTED)
            y -= 0.015
        else:
            y -= 0.012
    if page is not None:
        yield page


def pdf_report(result: AnalysisResult) -> bytes:
    """Facts, results, settings and every figure."""
    buffer = io.BytesIO()
    with PdfPages(buffer, metadata={
        "Title": "NeuroScope report", "Creator": f"NeuroScope {__version__}",
    }) as pdf:
        for page in _text_pages(result):
            pdf.savefig(page)
        for _, figure in _figures(result):
            pdf.savefig(figure)
    return buffer.getvalue()
