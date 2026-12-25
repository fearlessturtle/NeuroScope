"""Everything that can be saved."""

from __future__ import annotations

import streamlit as st

from neuroscope.core.pipeline import run_analysis
from neuroscope.core.recording import Recording
from neuroscope.exports import files
from neuroscope.exports.report import figure_images, pdf_report
from neuroscope.ui import state
from neuroscope.ui.components import header, section


def render(recording: Recording) -> None:
    header(
        "Data Export",
        "Every export names the origin, sampling rate, channels, duration and "
        "settings.", recording,
    )
    settings = state.settings()
    name = files.safe_name(recording.name)
    facts = settings.as_dict()

    def button(place, label, make, filename, mime="application/octet-stream"):
        place.download_button(
            label, make, file_name=filename, mime=mime, width="stretch",
            key=f"export_{filename}", on_click="ignore",
        )

    with section("Everything"):
        result = state.cached(
            "analysis", lambda: run_analysis(recording, settings), settings
        )
        st.caption("Uses the settings from the Settings page.")
        if st.button("Prepare report and package", type="primary"):
            with st.spinner("Drawing figures..."):
                images = figure_images(result)
                report = pdf_report(result)
                package = files.bundle(result, images, report)
            st.session_state.prepared = (
                st.session_state.active, state._hashable(settings), images,
                report, package,
            )
        ready = st.session_state.get("prepared")
        if ready and ready[:2] == (
            st.session_state.active, state._hashable(settings)
        ):
            images, report, package = ready[2:]
            a, b = st.columns(2)
            button(a, "Report (PDF)", report, f"{name}_report.pdf",
                   "application/pdf")
            button(b, "Package with all files (ZIP)", package,
                   f"{name}_neuroscope.zip", "application/zip")
            st.markdown("**Figures (PNG)**")
            columns = st.columns(4)
            for number, (title, image) in enumerate(images.items()):
                button(columns[number % 4], title.replace("_", " "), image,
                       f"{name}_{title}.png", "image/png")

    with section("Recording"):
        a, b, c = st.columns(3)
        button(a, "Signals, spikes, metadata (NumPy)",
               lambda: files.recording_npz(recording, facts), f"{name}.npz")
        button(b, "Metadata (JSON)",
               lambda: files.to_json(files.metadata(recording, facts)),
               f"{name}_metadata.json", "application/json")
        if recording.has_signals:
            if recording.signals.size <= files.MAX_CSV_VALUES:
                button(c, "Signals (CSV)",
                       lambda: files.signals_csv(recording),
                       f"{name}_signals.csv", "text/csv")
            else:
                c.caption("The signal is too long for CSV. Use NumPy.")
        if recording.history:
            st.caption("This recording was processed: "
                       + "; ".join(recording.history))

    with section("Results"):
        button(st, "All results (JSON)", lambda: files.results_json(result),
               f"{name}_results.json", "application/json")
        columns = st.columns(4)
        tables = dict(result.tables)
        if result.spectrum is not None:
            tables["power_spectrum"] = files.spectrum_table(result)
        if recording.waveforms:
            tables["waveforms"] = files.waveforms_table(recording)
        for number, (title, data) in enumerate(tables.items()):
            button(columns[number % 4], title.replace("_", " "),
                   lambda data=data: files.table_csv(data),
                   f"{name}_{title}.csv", "text/csv")
        for part, reason in result.skipped.items():
            st.caption(f"{part}: {reason}")
