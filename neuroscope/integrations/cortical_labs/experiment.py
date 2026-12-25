"""
Runs closed-loop experiments. On simulators only.

There are two ways to run a plan:

- ``run_model``: NeuroScope's own response model. Fast, and without cl-sdk.
- ``run_simulator``: the same model inside the simulator of cl-sdk, with the
  calls that a CL1 program uses: ``cl.open``, ``neurons.loop`` and
  ``neurons.stim``. It runs in its own process, so that it cannot disturb a
  live recording.

**NeuroScope never stimulates a CL1.** This module holds its only calls to
``stim()``, and the run ends before them unless ``cl.is_simulator()`` is True.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd

from neuroscope.core.experiment import (
    CLOSED,
    CONTROL,
    PULSE,
    ExperimentPlan,
    Rule,
    Schedule,
    check_plan,
    control_times,
    pulse_times,
)
from neuroscope.core.recording import MEA, SIMULATED, SYNTHETIC, Recording
from neuroscope.integrations.base import is_installed
from neuroscope.integrations.cortical_labs.layout import (
    CHANNEL_COUNT,
    MAX_CURRENT_UA,
    MAX_PHASE_CHARGE_NC,
    NOT_STIMULABLE,
    PULSE_STEP_US,
    channel_table,
)
from neuroscope.integrations.cortical_labs.response_model import (
    RATE,
    ResponseModel,
)

Decide = Callable[[float, list[tuple[float, int]]], bool]
ROOT = Path(__file__).resolve().parents[3]


def validate(plan: ExperimentPlan) -> None:
    check_plan(plan, CHANNEL_COUNT, NOT_STIMULABLE, MAX_CURRENT_UA,
               MAX_PHASE_CHARGE_NC, PULSE_STEP_US)


def _recording(
    plan: ExperimentPlan, condition: str, spikes: list[tuple[float, int]],
    pulses: list[float], origin: str, source: str,
) -> Recording:
    table = pd.DataFrame(spikes, columns=["timestamp_s", "channel"]).astype(
        {"timestamp_s": float, "channel": int}
    )
    return Recording(
        name=f"Experiment, {condition}",
        source=source,
        origin=origin,
        modality=MEA,
        channel_ids=list(range(CHANNEL_COUNT)),
        sampling_rate_hz=float(RATE),
        spikes=table.sort_values(
            ["timestamp_s", "channel"], ignore_index=True
        ),
        events=pd.DataFrame({
            "timestamp_s": pd.Series(pulses, dtype=float), "event": PULSE,
        }),
        stated_duration_s=plan.duration_s,
        device={"model": source},
        channel_metadata=channel_table(),
        source_metadata={
            "experiment": json.loads(plan.to_json()), "condition": condition,
            "rule": plan.describe(),
        },
        history=[f"experiment, {condition}"],
    )


def _model_run(
    plan: ExperimentPlan, decide: Decide
) -> tuple[list[tuple[float, int]], list[float]]:
    model = ResponseModel(plan.model, plan.seed)
    step = RATE // plan.ticks_per_second
    spikes, pulses = [], []
    for end in range(step, int(plan.duration_s * RATE) + 1, step):
        found = [(f / RATE, c) for f, c in model.advance(end)]
        spikes += found
        if decide(end / RATE, found):
            pulses.append(end / RATE)
            for channel in plan.stimulate_channels:
                model.stimulate(channel, plan.current_ua, end)
    return spikes, pulses


def run_model(plan: ExperimentPlan) -> dict[str, Recording]:
    """Closed loop and control, with the same spontaneous spikes."""
    validate(plan)
    source = "NeuroScope response model"
    closed = _recording(
        plan, CLOSED, *_model_run(plan, Rule(plan).update), SYNTHETIC, source
    )
    times = control_times(plan, len(pulse_times(closed)))
    control = _recording(
        plan, CONTROL, *_model_run(plan, Schedule(times).update), SYNTHETIC,
        source,
    )
    return {CLOSED: closed, CONTROL: control}


def repeats(plan: ExperimentPlan, count: int) -> list[ExperimentPlan]:
    """The same plan with other random seeds."""
    return [replace(plan, seed=plan.seed + n) for n in range(count)]


def simulator_available() -> bool:
    return is_installed("cl")


def _require_simulator(cl: Any) -> None:
    if cl.is_simulator() is not True:
        raise RuntimeError(
            "This computer is connected to a CL1. NeuroScope runs experiments "
            "on the simulator only and never stimulates living neurons."
        )


def _simulator_run(
    plan: ExperimentPlan, decide: Decide
) -> tuple[list[tuple[float, int]], list[float]]:
    import cl

    _require_simulator(cl)
    cl.sim.set_simulator_data_source(
        "neuroscope.integrations.cortical_labs.cl_model_source:"
        "ResponseSource",
        config={"seed": plan.seed, **asdict(plan.model)},
    )
    spikes, pulses = [], []
    design = cl.StimDesign(plan.pulse_us, -plan.current_ua,
                           plan.pulse_us, plan.current_ua)
    channels = cl.ChannelSet(*plan.stimulate_channels)
    try:
        with cl.open() as neurons:
            origin = None
            for tick in neurons.loop(
                ticks_per_second=plan.ticks_per_second,
                stop_after_seconds=plan.duration_s, ignore_jitter=True,
            ):
                result = tick.analysis
                if origin is None:
                    origin = int(result.start_timestamp)
                found = [
                    ((int(s.timestamp) - origin) / RATE, int(s.channel))
                    for s in result.spikes
                ]
                spikes += found
                # The times at which the simulator really sent the pulses.
                pulses += [
                    (int(s.timestamp) - origin) / RATE for s in result.stims
                    if int(s.channel) == plan.stimulate_channels[0]
                ]
                if decide((int(result.stop_timestamp) - origin) / RATE, found):
                    _require_simulator(cl)
                    neurons.stim(channels, design)
    finally:
        cl.sim.clear_simulator_data_source()
    return spikes, pulses


def _worker(plan_file: str, result_file: str) -> None:
    """Runs in the separate process."""
    plan = ExperimentPlan.from_json(Path(plan_file).read_bytes())
    validate(plan)
    closed = _simulator_run(plan, Rule(plan).update)
    times = control_times(plan, len(closed[1]))
    control = _simulator_run(plan, Schedule(times).update)
    Path(result_file).write_text(
        json.dumps({CLOSED: closed, CONTROL: control}), encoding="utf-8"
    )


def run_simulator(
    plan: ExperimentPlan, timeout_s: float = 600
) -> dict[str, Recording]:
    """Closed loop and control through the CL API of cl-sdk."""
    validate(plan)
    if not simulator_available():
        raise ValueError(
            "The Cortical Labs SDK is not installed. Run 'pip install cl-sdk', "
            "or use NeuroScope's own model."
        )
    environment = {
        **os.environ,
        "CL_SDK_ACCELERATED_TIME": "1", "CL_SDK_VISUALISATION": "0",
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])
        ),
    }
    with tempfile.TemporaryDirectory() as folder:
        files = [Path(folder) / "plan.json", Path(folder) / "result.json"]
        files[0].write_text(plan.to_json(), encoding="utf-8")
        try:
            done = subprocess.run(
                [sys.executable, "-m", __name__, *map(str, files)],
                env=environment, cwd=folder, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError(
                "The simulator took too long. Try a shorter experiment."
            ) from error
        if done.returncode or not files[1].is_file():
            lines = [x for x in done.stderr.splitlines() if x.strip()]
            reason = lines[-1] if lines else "no message"
            raise ValueError(f"The simulator run failed. {reason}")
        found = json.loads(files[1].read_text(encoding="utf-8"))
    return {
        condition: _recording(
            plan, condition, [tuple(s) for s in spikes], pulses, SIMULATED,
            "CL SDK simulator with NeuroScope's response model",
        )
        for condition, (spikes, pulses) in found.items()
    }


def as_script(plan: ExperimentPlan) -> str:
    """The same rule as a program that uses only the CL API."""
    validate(plan)
    first, last = plan.phases()["stimulation"]
    return f'''"""
Closed-loop experiment, written by NeuroScope.

{plan.describe()}

Run it with cl-sdk installed (pip install cl-sdk). It has never run on a
physical CL1. It stops when it finds one, so that nobody stimulates living
neurons by accident. Before you remove that check, have the plan reviewed by
the people responsible for the culture, and add cl recording as you need it.

The random data of the cl-sdk simulator does not react to pulses. To see a
reaction, run the plan in NeuroScope.
"""

from collections import deque

import cl

TRIGGER_CHANNELS = {set(plan.trigger_channels)!r}
STIMULATE_CHANNELS = {tuple(plan.stimulate_channels)!r}
MIN_SPIKES = {plan.min_spikes}
WINDOW_S = {plan.window_ms / 1000!r}
MIN_GAP_S = {plan.min_gap_ms / 1000!r}
STIMULATE_FROM_S, STIMULATE_UNTIL_S = {first!r}, {last!r}
DURATION_S = {plan.duration_s!r}
CURRENT_UA, PULSE_US = {plan.current_ua!r}, {plan.pulse_us}


def main():
    if not cl.is_simulator():
        raise SystemExit("A CL1 was found. Review this program first.")
    channels = cl.ChannelSet(*STIMULATE_CHANNELS)
    pulse = cl.StimDesign(PULSE_US, -CURRENT_UA, PULSE_US, CURRENT_UA)
    recent, last_pulse, pulses, origin = deque(), float("-inf"), 0, None

    with cl.open() as neurons:
        rate = neurons.get_frames_per_second()
        for tick in neurons.loop(ticks_per_second={plan.ticks_per_second},
                                 stop_after_seconds=DURATION_S):
            if origin is None:
                origin = tick.analysis.start_timestamp
            now = (tick.analysis.stop_timestamp - origin) / rate
            for spike in tick.analysis.spikes:
                if spike.channel in TRIGGER_CHANNELS:
                    recent.append((spike.timestamp - origin) / rate)
            while recent and recent[0] < now - WINDOW_S:
                recent.popleft()
            if (STIMULATE_FROM_S <= now < STIMULATE_UNTIL_S
                    and len(recent) >= MIN_SPIKES
                    and now - last_pulse >= MIN_GAP_S - 1e-9):
                neurons.stim(channels, pulse)
                recent.clear()
                last_pulse, pulses = now, pulses + 1
    print(f"Finished. {{pulses}} pulses were sent.")


if __name__ == "__main__":
    main()
'''


if __name__ == "__main__":
    _worker(*sys.argv[1:3])
