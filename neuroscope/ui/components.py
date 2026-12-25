"""Pieces shared by the pages."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from neuroscope.core.methods import METHODS, REFERENCES
from neuroscope.core.pipeline import working_channels
from neuroscope.core.recording import (
    EEG,
    MODALITIES,
    ORIGINS,
    RECORDED,
    SIMULATED,
    SYNTHETIC,
    UNKNOWN,
    Recording,
)
from neuroscope.exports.files import safe_name, table_csv
from neuroscope.ui.look import dress

log = logging.getLogger("neuroscope")

ORIGIN_LOOK = {
    SYNTHETIC: ("◇", "SYNTHETIC", "#9887EF"),
    SIMULATED: ("◈", "SIMULATED", "#D28E05"),
    RECORDED: ("●", "RECORDED", "#0AAC23"),
    UNKNOWN: ("?", "ORIGIN UNKNOWN", "#9AA8BD"),
}


def origin_banner(origin: str, source: str, name: str = "") -> None:
    """Say on every page what the numbers are."""
    icon, label, color = ORIGIN_LOOK[origin]
    parts = [f"<i>{icon}</i><b>{label}</b>", f"<span>{ORIGINS[origin]}</span>"]
    if name:
        parts.append(f"<span>{escape(name)}</span>")
    parts.append(f"<span>Source: {escape(source)}</span>")
    st.html(
        f'<div class="ns-origin" style="--mark:{color}">'
        + "".join(parts) + "</div>"
    )


def header(title: str, purpose: str, recording: Recording | None) -> None:
    st.title(title)
    st.caption(purpose)
    if recording is not None:
        origin_banner(recording.origin, recording.source, recording.name)


@contextmanager
def section(title: str = "") -> Iterator[None]:
    """
    One part of a page. A problem in it does not take down the rest.

    A ValueError is a message for the user. Anything else is a fault in the
    program, so it is logged as well.
    """
    if title:
        st.subheader(title)
    try:
        yield
    except (ValueError, np.linalg.LinAlgError) as error:
        st.info(str(error))
    except Exception as error:
        log.exception("%s failed", title or "A page section")
        st.error(f"This part failed: {type(error).__name__}: {error}")


def method_note(*names: str) -> None:
    """Basis, assumptions, limits and references of the methods used."""
    title = " and ".join(METHODS[n].title for n in names)
    with st.expander(f"About this method: {title}"):
        for name in names:
            method = METHODS[name]
            if len(names) > 1:
                st.markdown(f"**{method.title}**")
            text = (
                f"**Basis.** {method.basis}\n\n"
                f"**Assumes.** {method.assumes}\n\n"
                f"**Limits.** {method.limits}"
            )
            # A tilde or a dollar sign would start formatting.
            st.markdown(text.replace("$", r"\$").replace("~", r"\~"))
            if method.references:
                st.markdown("**References.** " + "; ".join(
                    f"[{REFERENCES[r][0]}]({REFERENCES[r][1]})"
                    for r in method.references
                ))


def number(value: Any, unit: str = "", digits: int = 3) -> str:
    """Format a value, or say that it is not available."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "Not available"
    if isinstance(value, (int, np.integer)):
        text = f"{value:,}"
    elif isinstance(value, (float, np.floating)):
        text = (
            f"{value:,.0f}" if abs(value) >= 10 ** digits
            else f"{value:.{digits}g}"
        )
    else:
        return str(value)
    return f"{text} {unit}".strip()


def metrics(values: dict[str, Any], columns: int = 4) -> None:
    items = list(values.items())
    for first in range(0, len(items), columns):
        row = st.columns(columns)
        for column, (label, value) in zip(row, items[first:first + columns]):
            column.metric(
                label, value if isinstance(value, str) else number(value)
            )


def chart(figure: Any, key: str, **options: Any) -> Any:
    return st.plotly_chart(
        dress(figure), key=key, width="stretch",
        config={
            "displaylogo": False,
            "toImageButtonOptions": {
                "format": "png", "scale": 2, "filename": f"neuroscope_{key}",
            },
        },
        **options,
    )


def table(data: pd.DataFrame, key: str, name: str, limit: int = 5_000) -> None:
    """Show a table with a button that downloads all of it."""
    if data.empty:
        st.info("Nothing was found with these settings.")
        return
    if len(data) > limit:
        st.caption(f"Showing the first {limit:,} of {len(data):,} rows.")
    st.dataframe(
        data.head(limit), width="stretch", key=f"{key}_table",
        hide_index=isinstance(data.index, pd.RangeIndex),
    )
    st.download_button(
        f"Download {name} (CSV)", lambda: table_csv(data),
        file_name=f"{safe_name(name)}.csv", mime="text/csv",
        key=f"{key}_download", on_click="ignore",
    )


def pick_channels(
    recording: Recording, key: str, count: int = 8, limit: int | None = None
) -> list[int]:
    options = recording.channel_ids
    chosen = st.multiselect(
        "Channels", options,
        default=[c for c in working_channels(recording)][:count],
        key=f"{key}_{st.session_state.active}", max_selections=limit,
    )
    if not chosen:
        raise ValueError("Select at least one channel.")
    return chosen


def pick_channel(
    recording: Recording, key: str, options: list[int] | None = None
) -> int:
    options = options or working_channels(recording)
    return st.selectbox(
        "Channel", options, key=f"{key}_{st.session_state.active}"
    )


def pick_time(
    recording: Recording, key: str, window_s: float | None = None
) -> tuple[float, float]:
    """A time range. Starts with at most ``window_s`` seconds."""
    if recording.has_signals:
        first = recording.signal_start_s
        last = first + len(recording.signals) / recording.sampling_rate_hz
    else:
        first = recording.start_s
        last = first + recording.duration_s
        if recording.has_spikes:
            times = recording.spikes["timestamp_s"]
            first, last = min(first, times.min()), max(last, times.max())
    first, last = float(first), float(last)
    if last - first < 0.01:
        return first, last
    end = last if window_s is None else min(last, first + window_s)
    return st.slider(
        "Time (s)", first, last, (first, end),
        step=min(0.01, (last - first) / 100), format="%.2f",
        key=f"{key}_{st.session_state.active}",
    )


def need_signal(recording: Recording) -> None:
    if not recording.has_signals:
        raise ValueError(
            "This recording holds spike times without a voltage signal, so "
            "this analysis does not apply."
        )
    if recording.missing_samples:
        raise ValueError(
            f"{recording.missing_samples:,} samples are missing. Open Signal "
            "Analysis, Clean, to fill short gaps first."
        )


def spikes_apply(recording: Recording) -> bool:
    """False, with an explanation, for data that cannot show spikes."""
    if recording.modality == EEG:
        st.info(
            "This is a surface recording such as EEG. It does not show the "
            "spikes of single cells, so spike analysis is switched off."
        )
        return False
    return True


def facts(recording: Recording) -> dict[str, str]:
    return {
        "Electrodes": MODALITIES[recording.modality],
        "Duration": number(recording.duration_s, "s") + (
            " (first to last spike)" if recording.duration_is_estimated
            else ""
        ),
        "Channels": str(recording.channel_count),
        "Sampling rate": (
            f"{recording.sampling_rate_hz:,.6g} Hz"
            if recording.sampling_rate_hz else "Not stated"
        ),
        "Units": recording.units if recording.has_signals else "None",
        "Device": ", ".join(
            f"{k.replace('_', ' ')}: {v}" for k, v in recording.device.items()
            if isinstance(v, (str, int, float))
        ) or "Not stated",
        "Processing": "; ".join(recording.history) or "None",
    }
