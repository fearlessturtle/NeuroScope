"""Teaching a simulated network: learning, controls and the page."""

import json
import re
import subprocess
import sys

import numpy as np
import pytest

from neuroscope.case_studies import first_lesson
from neuroscope.core.teaching import (
    BAD,
    GAMES,
    GOOD,
    SCRAMBLED,
    SENSE,
    SILENT,
    TAUGHT,
    DoubleSlit,
    Food,
    Lesson,
    Played,
    QubitLock,
    motor_groups,
    teach,
)
from neuroscope.integrations.cortical_labs.layout import NOT_STIMULABLE
from neuroscope.integrations.cortical_labs.quantum_program import as_script
from neuroscope.ui.pages.teach import verdict


@pytest.mark.parametrize("game", GAMES)
def test_only_useful_feedback_teaches(game):
    found = teach(Lesson(game, 10, 12)).summary()
    assert found.loc[TAUGHT, "last"] > found.loc[TAUGHT, "first"] + 10
    for control in (SCRAMBLED, SILENT):
        assert abs(found.loc[control, "last"]
                   - found.loc[control, "first"]) < 9
        assert found.loc[TAUGHT, "last"] > found.loc[control, "last"] + 20


def test_a_network_that_cannot_change_learns_nothing():
    played = teach(Lesson(Food.name, 5, 6, learning=0.0))
    parts = [played.scores.query("condition == @c")["score"].to_numpy()
             for c in (TAUGHT, SCRAMBLED, SILENT)]
    # Without learning the three groups are the same networks in the same game.
    assert np.array_equal(parts[0], parts[1])
    assert np.array_equal(parts[0], parts[2])
    assert np.array_equal(played.connections["before"],
                          played.connections["after"])
    assert "no learning" in verdict(played)


def test_the_same_seed_gives_the_same_lesson():
    lesson = Lesson(Food.name, 3, 4)
    a, b = teach(lesson), teach(lesson)
    assert a.to_json() == b.to_json()
    assert Played.from_json(a.to_json()).to_json() == a.to_json()


def test_the_shipped_lesson_can_be_repeated():
    shipped, again = first_lesson.played(), teach(Lesson())
    assert shipped.lesson == again.lesson
    assert np.allclose(shipped.summary()["last"], again.summary()["last"],
                       atol=0.01)
    assert shipped.replays == json.loads(json.dumps(again.replays))
    assert "feedback did it" in verdict(shipped)


def test_the_double_slit_shows_what_landed_and_judges_the_answer():
    game = DoubleSlit(400, np.random.default_rng(0))
    watched, landed = game.watched.copy(), game.landed.copy()
    pulses = game.sense()
    assert pulses.shape == (400, len(SENSE))
    assert (pulses.sum(1) == DoubleSlit.electrons).all()
    # Stripes: bright, dark, dark, bright, on each half of the screen.
    bright = pulses[:, [0, 3, 4, 7]].sum(1) / DoubleSlit.electrons
    assert bright[~watched].mean() > 0.78
    assert abs(bright[watched].mean() - 0.5) < 0.04
    assert game.picture(5) == [int(watched[5]), *landed[5].round(3)]
    # Answer 1 says that somebody watched.
    outcome = game.act(np.ones(400, dtype=int))
    assert np.array_equal(outcome == GOOD, watched)
    assert not np.array_equal(game.landed, landed)


def test_the_qubit_turns_for_sure_and_answers_by_chance():
    game = QubitLock(4, np.random.default_rng(0))
    game.place[:] = [1, 7, 1, 0]
    assert game.sense().argmax(1).tolist() == [1, 7, 1, 0]
    # Towards up is good. Away from it, or away from up itself, is not.
    assert game.act(np.array([0, 2, 2, 0])).tolist() == [GOOD, GOOD, BAD, BAD]
    assert game.place.tolist() == [0, 0, 2, 7]
    many = QubitLock(40_000, np.random.default_rng(1))
    for place, chance in ((0, 1), (1, 0.854), (2, 0.5), (4, 0)):
        many.place[:] = place
        good = (many.act(np.ones(40_000, dtype=int)) == GOOD).mean()
        assert abs(good - chance) < 0.01
    assert (many.measured == 4).all()


def test_food_calls_moves_towards_the_food_good():
    game = Food(4, np.random.default_rng(0))
    game.at[:], game.turn[:] = 3, 0
    game.food[:] = [[3, 6], [6, 3], [0, 3], [3, 0]]
    assert game.sense().argmax(1).tolist() == [0, 2, 6, 4]
    # Ahead, right and left are right. Walking on with the food behind is not.
    assert game.act(np.array([1, 2, 0, 1])).tolist() == [GOOD] * 3 + [BAD]
    assert game.at[0].tolist() == [3, 4] and game.at[1].tolist() == [3, 3]


def test_the_electrodes_exist_and_have_one_job():
    for moves in (2, 3):
        motor = [c for group in motor_groups(moves) for c in group]
        used = [*SENSE, *motor]
        assert len(set(used)) == len(used)
        assert not set(used) & set(NOT_STIMULABLE) and max(used) < 64


def test_bad_lessons_are_refused():
    for wrong in (Lesson("Chess"), Lesson(minutes=0), Lesson(cultures=1),
                  Lesson(learning=1.0)):
        with pytest.raises(ValueError):
            teach(wrong)


def test_the_page_teaches_and_says_that_it_is_simulated(open_page):
    app = open_page("Teach the Neurons")
    assert not app.exception
    data = json.loads(app.get("component_instance")[0].proto.json_args)["data"]
    assert data["mode"] == "lesson" and data["game"] == DoubleSlit.name
    assert data["frames"] == first_lesson.played().replays
    assert any("No living cells" in i.value for i in app.info)
    app.selectbox[0].set_value(Food.name)
    next(s for s in app.slider if "lesson" in s.label).set_value(4)
    next(b for b in app.button if b.label == "Start the lesson").click().run()
    assert not app.exception
    data = json.loads(app.get("component_instance")[0].proto.json_args)["data"]
    assert data["game"] == Food.name and len(data["moves"]) == 3


def test_the_program_refuses_a_real_device(tmp_path):
    code = as_script(10)
    compile(code, "double_slit.py", "exec")
    before, after = code.split("def main():")
    assert ".stim(" not in before
    assert after.index("is_simulator") < after.index("cl.open")
    (tmp_path / "cl.py").write_text(
        "def is_simulator():\n    return False\n", encoding="utf-8"
    )
    (tmp_path / "double_slit.py").write_text(code, encoding="utf-8")
    done = subprocess.run([sys.executable, "double_slit.py"], cwd=tmp_path,
                          capture_output=True, text=True)
    assert done.returncode and "Review this program" in done.stderr


@pytest.mark.slow
def test_the_program_plays_in_the_simulator(tmp_path):
    pytest.importorskip("cl")
    import os

    (tmp_path / "double_slit.py").write_text(as_script(2.0),
                                      encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "double_slit.py"], cwd=tmp_path, capture_output=True,
        text=True, timeout=200, env={
            **os.environ, "CL_SDK_ACCELERATED_TIME": "1",
            "CL_SDK_VISUALISATION": "0",
        },
    )
    right, asked = map(int, re.search(r"(\d+) of (\d+) answers",
                                      done.stdout).groups())
    assert 0 < right < asked
