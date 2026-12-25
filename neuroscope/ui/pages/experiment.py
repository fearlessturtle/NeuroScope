"""Design a closed-loop experiment and try it on a simulator."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from neuroscope.core.experiment import (
    CLOSED,
    CONTROL,
    ExperimentPlan,
    ModelSettings,
    channel_change,
    over_repeats,
    phase_results,
    pulse_times,
)
from neuroscope.core.recording import Recording
from neuroscope.core.stimulus import peristimulus_histogram, usable_events
from neuroscope.integrations.cortical_labs import experiment as runs
from neuroscope.integrations.cortical_labs.layout import (
    CHANNEL_COUNT,
    MAX_CURRENT_UA,
    NOT_STIMULABLE,
)
from neuroscope.ui import state
from neuroscope.ui.components import (
    chart,
    header,
    method_note,
    metrics,
    origin_banner,
    section,
    table,
)
from neuroscope.ui.scenes import scene, use_scenes
from neuroscope.visualization import study
from neuroscope.visualization.scene_data import (
    experiment_scene as study_scene,
)

OWN, SDK = "NeuroScope model", "Cortical Labs simulator"
USABLE = [c for c in range(CHANNEL_COUNT) if c not in NOT_STIMULABLE]

EXAMPLES = {
    "Link two channels": ExperimentPlan(),
    "Answer bursts only": ExperimentPlan(
        trigger_channels=(18, 19, 26, 27), min_spikes=3, window_ms=50.0,
        stimulate_channels=(45,), model=ModelSettings(rate_hz=3.0),
    ),
    "Pulse that does nothing": ExperimentPlan(
        model=ModelSettings(response=0.0),
    ),
}
NOTES = {
    "Link two channels": "Channel 45 is stimulated whenever channel 27 "
                         "fires, so 45 starts to follow 27.",
    "Answer bursts only": "Three spikes on four neighbouring channels within "
                          "50 ms trigger the pulse. Single spikes do not.",
    "Pulse that does nothing": "The network ignores pulses here. The result "
                               "should show no difference to the control.",
}


def render(recording: Recording | None) -> None:
    header(
        "Experiment Builder",
        "Set a rule such as \"when this channel fires, stimulate that one\", "
        "and see on a simulator what it changes.", None,
    )
    st.info(
        "Everything here is simulated. NeuroScope never stimulates a CL1. The "
        "simulated network is made up, so a result shows that the rule works "
        "as designed, not how living neurons would react."
    )
    s = st.session_state
    s.setdefault("plan", EXAMPLES["Link two channels"])
    s.setdefault("plan_version", 0)
    with section():
        _choose()
    with section():
        plan, engine, count, start = _form(s.plan)
        if start:
            s.plan = plan
            _run(plan, engine, count)
    done = s.get("experiment")
    if done:
        with section():
            _results(*done)
    else:
        st.caption("Press Run experiment to see the result.")


def _load(plan: ExperimentPlan) -> None:
    st.session_state.plan = plan
    st.session_state.plan_version += 1
    st.session_state.pop("experiment", None)


def _choose() -> None:
    columns = st.columns(len(EXAMPLES))
    for column, (name, plan) in zip(columns, EXAMPLES.items()):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(NOTES[name])
            if st.button("Use this example", key=f"example_{name}",
                         width="stretch"):
                _load(plan)
                st.rerun()
    with st.expander("Open a saved plan"):
        upload = st.file_uploader("Plan (JSON)", ["json"], key="plan_file")
        if upload and st.button("Open plan"):
            plan = ExperimentPlan.from_json(upload.getvalue())
            runs.validate(plan)
            _load(plan)
            st.rerun()


def _usable(channels: tuple[int, ...]) -> list[int]:
    """Only channels the form can show. A plan is checked again on Run."""
    return [c for c in channels if c in USABLE]


def _form(now: ExperimentPlan) -> tuple[ExperimentPlan, str, int, bool]:
    version = st.session_state.plan_version

    def key(name: str) -> str:
        return f"{name}_{version}"

    with st.form("experiment_form"):
        a, b = st.columns(2)
        a.markdown("**When these channels fire**")
        trigger = a.multiselect(
            "Trigger channels", USABLE, _usable(now.trigger_channels),
            key=key("trigger"),
        )
        a1, a2 = a.columns(2)
        spikes = a1.number_input("Spikes needed, together", 1, 50,
                                 now.min_spikes, key=key("spikes"))
        window = a2.number_input("Within (ms)", 1.0, 1000.0, now.window_ms,
                                 key=key("window"))
        b.markdown("**Stimulate these**")
        target = b.multiselect(
            "Stimulated channels", USABLE, _usable(now.stimulate_channels),
            key=key("target"),
        )
        b1, b2 = b.columns(2)
        current = b1.number_input("Current (uA)", 0.1, MAX_CURRENT_UA,
                                  now.current_ua, 0.1, key=key("current"))
        gap = b2.number_input("Shortest time between pulses (ms)", 20.0,
                              60_000.0, now.min_gap_ms, key=key("gap"))
        st.markdown("**For how long**")
        c = st.columns(4)
        baseline = c[0].number_input("Baseline (s)", 5.0, 200.0,
                                     now.baseline_s, key=key("baseline"))
        middle = c[1].number_input("Stimulation (s)", 5.0, 300.0,
                                   now.stimulation_s, key=key("middle"))
        recovery = c[2].number_input("Recovery (s)", 0.0, 200.0,
                                     now.recovery_s, key=key("recovery"))
        seed = c[3].number_input("Random seed", 0, 999_999, now.seed,
                                 key=key("seed"))
        with st.expander("Simulated network and timing"):
            d = st.columns(3)
            rate = d[0].slider("Spontaneous rate per channel (Hz)", 0.1, 20.0,
                               now.model.rate_hz, key=key("rate"))
            response = d[1].slider(
                "How readily it answers a pulse", 0.0, 1.0,
                now.model.response, key=key("response"),
            )
            spread = d[2].slider(
                "Reach of a pulse (electrode distances)", 0.2, 4.0,
                now.model.spread, key=key("spread"),
            )
            width = d[0].number_input("Pulse width per phase (us)", 20, 1000,
                                      now.pulse_us, 20, key=key("width"))
            speeds = [50, 100, 200, 250]
            ticks = d[1].selectbox(
                "Decisions per second", speeds,
                speeds.index(now.ticks_per_second)
                if now.ticks_per_second in speeds else 1, key=key("ticks"),
            )
        e = st.columns([2, 2, 1])
        engines = [OWN]
        if not state.is_demo() and runs.simulator_available():
            engines.append(SDK)
        engine = e[0].radio(
            "Run on", engines, horizontal=True,
            help="Both use the same made-up network. The Cortical Labs "
                 "simulator goes through the real CL API and takes longer.",
        )
        count = e[1].slider(
            "Repeats with other random activity", 1, 20, 10,
            help="Shows how much the result varies by chance. The Cortical "
                 "Labs simulator runs once.",
        )
        start = e[2].form_submit_button("Run experiment", type="primary",
                                        width="stretch")
    plan = ExperimentPlan(
        trigger_channels=tuple(trigger), min_spikes=int(spikes),
        window_ms=float(window), stimulate_channels=tuple(target),
        current_ua=float(current), pulse_us=int(width),
        min_gap_ms=float(gap), baseline_s=float(baseline),
        stimulation_s=float(middle), recovery_s=float(recovery),
        ticks_per_second=int(ticks), seed=int(seed),
        model=ModelSettings(float(rate), float(response), float(spread)),
    )
    return plan, engine, int(count), start


def _run(plan: ExperimentPlan, engine: str, count: int) -> None:
    st.session_state.pop("experiment", None)
    runs.validate(plan)
    count = 1 if engine == SDK else count
    if count * plan.duration_s * plan.model.rate_hz > 8_000:
        raise ValueError(
            "This is a lot of activity to simulate. Use fewer repeats, a "
            "shorter experiment or a lower rate."
        )
    tables, first = [], None
    bar = st.progress(0.0, "Running the closed loop and its control...")
    for number, chosen in enumerate(runs.repeats(plan, count)):
        try:
            pair = (runs.run_simulator if engine == SDK
                    else runs.run_model)(chosen)
        except ValueError:
            # A rare trigger can stay silent in one repeat, not in the first.
            if first is None:
                raise
            continue
        first = first or pair
        tables += [phase_results(chosen, r, c) for c, r in pair.items()]
        bar.progress((number + 1) / count)
    bar.empty()
    st.session_state.experiment = (plan, first, tables)


def _results(plan: ExperimentPlan, pair: dict, tables: list) -> None:
    closed, control = pair[CLOSED], pair[CONTROL]
    origin_banner(closed.origin, closed.source, "Closed loop and control")
    summary = over_repeats(tables)
    count = len(tables) // 2

    def followed(condition: str) -> float:
        return summary.loc[(condition, "stimulation"),
                           ("median", "followed_percent")]

    st.markdown(
        f"**{plan.describe()}** During stimulation, the stimulated channels "
        f"followed {followed(CLOSED):.0f} % of the trigger spikes within "
        f"50 ms. In the control, which got as many pulses at random times, it "
        f"was {followed(CONTROL):.0f} %."
    )
    metrics({
        "Pulses": len(pulse_times(closed)),
        "Followed, closed loop": f"{followed(CLOSED):.0f} %",
        "Followed, control": f"{followed(CONTROL):.0f} %",
        "Repeats": count,
    })
    left, right = st.columns(2)
    with left, section():
        chart(study.followed_by_phase(summary), "experiment_phases")
        st.caption(
            f"Median of {count} runs. Lines show the lowest and highest."
            if count > 1 else "One run. More repeats show the variation."
        )
    with right, section():
        curves = {}
        first, last = plan.phases()["stimulation"]
        for condition, run in pair.items():
            triggers = run.spikes.loc[
                run.spikes["channel"].isin(plan.trigger_channels),
                "timestamp_s",
            ]
            times = usable_events(triggers.to_numpy(), first, last, 0.1, 0.1)
            curves[condition] = peristimulus_histogram(
                run.spikes[
                    run.spikes["channel"].isin(plan.stimulate_channels)
                ], times, 0.1, 0.1, 5.0,
            )[0]
        chart(study.around_triggers(
            curves, "Rate around trigger spikes"
        ), "experiment_curves")
        st.caption(
            "Stimulated channels, first run. The peak comes after the trigger, because the rule reacts at "
            f"the end of a {1000 / plan.ticks_per_second:g} ms step."
        )
    with section():
        chart(study.experiment_raster(
            plan, closed.spikes, pulse_times(closed)
        ), "experiment_raster")
    with section("Change on the array"):
        change = channel_change(plan, closed)
        change = change[change["channel"].isin(USABLE)]
        if use_scenes():
            scene(study_scene(plan, closed, change, pulse_times(closed)),
                  "experiment_replay", 520)
            st.caption(
                "The first seconds of stimulation. White flashes are spikes, "
                "amber ones are pulses, and height is the rate during "
                "stimulation. Slow it down to see the pulse follow the "
                "trigger."
            )
        chart(study.array_change(change, plan), "experiment_map")
        st.caption(
            "Closed loop, first run. T triggers, S is stimulated. It is one "
            "run, so small differences between channels are chance."
        )
    with st.expander("All numbers"):
        flat = summary.copy()
        flat.columns = [f"{c} {s}" for s, c in flat.columns]
        table(flat.reset_index().round(2), "experiment_table",
              "experiment results")

    with section("Take it with you"):
        a, b, c = st.columns(3)
        a.download_button("Plan (JSON)", plan.to_json(), "experiment.json",
                          "application/json", width="stretch",
                          on_click="ignore")
        b.download_button(
            "Program for the CL API (Python)", runs.as_script(plan),
            "closed_loop.py", "text/x-python", width="stretch",
            on_click="ignore",
            help="Uses only the CL API, and stops if it finds a CL1.",
        )
        if c.button("Analyse both runs", width="stretch",
                    help="Adds them to the recordings, for all other pages."):
            for run in (control, closed):
                state.add(replace(run))
            st.rerun()
    method_note("closed_loop")
