"""The closed-loop experiment builder. Simulators only, no hardware."""

import json
from dataclasses import replace

import numpy as np
import pytest

from neuroscope.core.experiment import (
    CLOSED,
    CONTROL,
    ExperimentPlan,
    ModelSettings,
    Rule,
    Schedule,
    channel_change,
    control_times,
    over_repeats,
    phase_results,
    pulse_times,
)
from neuroscope.integrations.cortical_labs import experiment as runs
from neuroscope.integrations.cortical_labs.response_model import (
    RATE,
    ResponseModel,
)

SHORT = ExperimentPlan(baseline_s=5.0, stimulation_s=5.0, recovery_s=5.0)


@pytest.fixture(scope="module")
def pair():
    return runs.run_model(SHORT)


def test_a_plan_survives_saving_and_opening():
    plan = replace(SHORT, trigger_channels=(1, 2), model=ModelSettings(2.0))
    assert ExperimentPlan.from_json(plan.to_json()) == plan
    assert "channels 1, 2" in plan.describe()


@pytest.mark.parametrize("text", [
    "{}", "not json", '{"neuroscope_experiment": 2}',
    '{"neuroscope_experiment": 1, "trigger_channels": [1]}',
])
def test_a_foreign_file_is_refused(text):
    with pytest.raises(ValueError, match="not an experiment plan"):
        ExperimentPlan.from_json(text)


def test_a_plan_with_a_bad_number_is_refused():
    good = json.loads(SHORT.to_json())
    bad = {**good, "current_ua": float("inf")}
    with pytest.raises(ValueError):
        ExperimentPlan.from_json(json.dumps(bad))


@pytest.mark.parametrize("change, message", [
    ({"stimulate_channels": ()}, "at least one"),
    ({"stimulate_channels": (0,)}, "ground or reference"),
    ({"trigger_channels": (4,)}, "ground or reference"),
    ({"stimulate_channels": (99,)}, "0 to 63"),
    ({"trigger_channels": (27, 27)}, "listed twice"),
    ({"stimulate_channels": (27,)}, "cannot trigger"),
    ({"current_ua": 12.0}, "up to 9"),
    ({"current_ua": 9.0, "pulse_us": 500}, "nC"),
    ({"pulse_us": 30}, "multiple of 20"),
    ({"min_gap_ms": 5.0}, "at least 20 ms"),
    ({"baseline_s": 1.0}, "at least 5 s"),
    ({"stimulation_s": 1000.0}, "10 minutes"),
    ({"ticks_per_second": 1000}, "20 to 250"),
    ({"model": ModelSettings(rate_hz=100.0)}, "out of range"),
])
def test_an_impossible_plan_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        runs.validate(replace(SHORT, **change))


def test_the_limits_match_the_sdk():
    cl = pytest.importorskip("cl")
    plan = replace(SHORT, current_ua=9.0, pulse_us=160)
    runs.validate(plan)
    cl.StimDesign(plan.pulse_us, -plan.current_ua, plan.pulse_us,
                  plan.current_ua)
    with pytest.raises(ValueError):
        cl.StimDesign(160, -9.5, 160, 9.5)
    with pytest.raises(ValueError):
        cl.StimDesign(500, -9.0, 500, 9.0)


def test_the_rule_waits_for_enough_spikes_and_keeps_the_gap():
    plan = replace(SHORT, trigger_channels=(3,), min_spikes=2,
                   window_ms=100.0, min_gap_ms=200.0)
    rule = Rule(plan)
    during = plan.phases()["stimulation"][0] + 1
    assert not rule.update(during, [(during, 3)])
    assert not rule.update(during + 0.01, [(during + 0.01, 9)])
    assert rule.update(during + 0.05, [(during + 0.05, 3)])
    assert not rule.update(
        during + 0.1, [(during + 0.1, 3), (during + 0.1, 3)]
    )
    assert rule.update(during + 0.3, [(during + 0.3, 3)] * 2)


def test_the_rule_is_silent_outside_the_stimulation_phase():
    rule = Rule(SHORT)
    assert not rule.update(1.0, [(1.0, 27)])
    assert not rule.update(SHORT.duration_s - 1, [(SHORT.duration_s - 1, 27)])


def test_spikes_are_not_counted_twice():
    plan = replace(SHORT, min_spikes=1, min_gap_ms=20.0)
    rule = Rule(plan)
    when = plan.phases()["stimulation"][0] + 1
    assert rule.update(when, [(when, 27)])
    assert not rule.update(when + 0.05, [])


def test_the_control_sends_the_same_number_of_pulses_in_the_phase():
    times = control_times(SHORT, 7)
    first, last = SHORT.phases()["stimulation"]
    assert len(times) == 7
    assert first <= times.min() and times.max() <= last
    assert np.diff(times).min() >= SHORT.min_gap_ms / 1000

    schedule = Schedule(times)
    fired = [t for t in np.arange(0, SHORT.duration_s, 0.01)
             if schedule.update(t, [])]
    assert len(fired) == 7


def test_a_rule_that_never_fires_says_so():
    with pytest.raises(ValueError, match="never fired"):
        control_times(SHORT, 0)


def test_the_model_answers_a_pulse_near_the_electrode():
    model = ResponseModel(ModelSettings(rate_hz=0.001, response=1.0), 1)
    model.advance(RATE)
    model.stimulate(27, 1.0, RATE)
    answers = model.advance(2 * RATE)
    assert answers, "the model did not answer at all"
    first = min(frame for frame, _ in answers)
    assert first >= RATE + int(0.003 * RATE)        # never instant
    place = np.array([(c % 8, c // 8) for c in range(64)])
    far = [
        np.hypot(*(place[channel] - place[27])) for _, channel in answers
    ]
    assert np.median(far) < 2.5                    # close to the electrode


def test_a_pulse_changes_nothing_in_a_network_that_ignores_pulses():
    quiet = ResponseModel(ModelSettings(response=0.0), 5)
    loud = ResponseModel(ModelSettings(response=0.0), 5)
    quiet.advance(RATE)
    loud.advance(RATE)
    loud.stimulate(27, 9.0, RATE)
    assert quiet.advance(3 * RATE) == loud.advance(3 * RATE)


def test_a_stronger_pulse_is_answered_more_often():
    answers = []
    for current in (0.2, 9.0):
        model = ResponseModel(ModelSettings(rate_hz=0.001, response=1.0), 7)
        model.advance(RATE)
        model.stimulate(27, current, RATE)
        answers.append(len(model.advance(2 * RATE)))
    assert answers[0] < answers[1]


def test_the_model_keeps_a_refractory_period():
    model = ResponseModel(ModelSettings(rate_hz=20.0, response=1.0), 2)
    model.stimulate(27, 9.0, 0)
    spikes = model.advance(10 * RATE)
    for channel in {c for _, c in spikes}:
        times = sorted(f for f, c in spikes if c == channel)
        assert all(b - a >= 0.003 * RATE for a, b in zip(times, times[1:]))


def test_a_run_is_labelled_and_carries_its_plan(pair):
    for condition, recording in pair.items():
        assert recording.origin == "synthetic" and not recording.is_real
        assert recording.sampling_rate_hz == RATE
        assert recording.channel_count == 64
        assert recording.source_metadata["condition"] == condition
        assert ExperimentPlan.from_json(json.dumps({
            k: v for k, v in
            recording.source_metadata["experiment"].items()
        })) == SHORT
        assert recording.spikes["timestamp_s"].is_monotonic_increasing


def test_pulses_fall_in_the_stimulation_phase_only(pair):
    first, last = SHORT.phases()["stimulation"]
    for recording in pair.values():
        times = pulse_times(recording)
        assert len(times)
        assert times.min() >= first and times.max() < last


def test_both_conditions_start_from_the_same_activity(pair):
    first = SHORT.phases()["stimulation"][0]
    before = [
        r.spikes[r.spikes["timestamp_s"] < first].reset_index(drop=True)
        for r in pair.values()
    ]
    assert before[0].equals(before[1])
    assert len(before[0]) > 10


def test_the_closed_loop_links_the_channels_and_the_control_does_not(pair):
    results = {
        condition: phase_results(SHORT, recording, condition)
        .set_index("phase")["followed_percent"]
        for condition, recording in pair.items()
    }
    closed, control = results[CLOSED], results[CONTROL]
    assert closed["stimulation"] > closed["baseline"] + 10
    assert closed["stimulation"] > control["stimulation"] + 10
    assert abs(closed["recovery"] - control["recovery"]) < 20


def test_a_network_that_ignores_pulses_shows_no_effect():
    plan = replace(SHORT, model=ModelSettings(response=0.0))
    pair = runs.run_model(plan)
    results = {
        c: phase_results(plan, r, c).set_index("phase")["followed_percent"]
        for c, r in pair.items()
    }
    assert abs(
        results[CLOSED]["stimulation"] - results[CONTROL]["stimulation"]
    ) < 15


def test_repeats_differ_but_stay_comparable():
    plans = runs.repeats(SHORT, 3)
    assert [p.seed for p in plans] == [SHORT.seed + n for n in range(3)]
    tables = [
        phase_results(plan, recording, condition)
        for plan in plans
        for condition, recording in runs.run_model(plan).items()
    ]
    summary = over_repeats(tables)
    middle = summary.loc[(CLOSED, "stimulation")]
    assert (middle["lowest"]["followed_percent"]
            <= middle["median"]["followed_percent"]
            <= middle["highest"]["followed_percent"])
    assert len({t["trigger_hz"].iloc[0] for t in tables}) > 1


def test_the_change_on_the_array_covers_every_channel(pair):
    change = channel_change(SHORT, pair[CLOSED])
    assert len(change) == 64
    assert change["change_hz"].notna().all()
    stimulated = change.set_index("channel").loc[
        list(SHORT.stimulate_channels), "change_hz"
    ]
    assert (stimulated > 0).all()


def test_the_written_program_is_valid_python_and_refuses_a_cl1(tmp_path):
    import ast
    import subprocess
    import sys

    text = runs.as_script(SHORT)
    ast.parse(text)
    assert "cl.is_simulator()" in text
    path = tmp_path / "closed_loop.py"
    path.write_text(text, encoding="utf-8")
    code = (
        "import sys, types\n"
        "fake = types.ModuleType('cl')\n"
        "fake.is_simulator = lambda: False\n"
        "fake.ChannelSet = fake.StimDesign = lambda *a: None\n"
        "fake.open = None\n"
        "sys.modules['cl'] = fake\n"
        f"exec(open({str(path)!r}).read().replace('__main__', '__run__'))\n"
        "main()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=60)
    assert "A CL1 was found" in done.stderr


@pytest.mark.slow
def test_the_sdk_simulator_gives_the_same_result_as_the_model():
    pytest.importorskip("cl")
    plan = replace(SHORT, stimulation_s=10.0, recovery_s=0.0)
    through_sdk = runs.run_simulator(plan)
    own = runs.run_model(plan)
    for condition, recording in through_sdk.items():
        assert recording.origin == "simulated"
        assert "CL SDK simulator" in recording.source
        mine = own[condition]
        assert len(recording.spikes) == len(mine.spikes)
        assert np.allclose(
            recording.spikes["timestamp_s"], mine.spikes["timestamp_s"],
            atol=1 / plan.ticks_per_second,
        )
        assert len(pulse_times(recording)) == len(pulse_times(mine))


def test_a_run_needs_the_sdk(monkeypatch):
    monkeypatch.setattr(runs, "simulator_available", lambda: False)
    with pytest.raises(ValueError, match="not installed"):
        runs.run_simulator(SHORT)


def test_a_real_cl1_is_refused(monkeypatch):
    import types
    with pytest.raises(RuntimeError, match="never stimulates"):
        runs._require_simulator(types.SimpleNamespace(is_simulator=lambda: 0))
