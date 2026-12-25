"""
Closed-loop tasks: activity moves something, and the outcome comes back.

The games and the network that plays them are those of ``core.teaching``. This
module adds more ways of giving feedback, several sessions with breaks, and a
record of every trial. **The network is simulated, and that orderly feedback
strengthens its recent connections is written into it.**
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroscope.core.teaching import (
    BAD,
    GOOD,
    SENSE,
    Culture,
    DoubleSlit,
    Food,
    QubitLock,
    Shapes,
    motor_groups,
)
from neuroscope.learning.behavior.maze import Maze
from neuroscope.learning.decoding import decode
from neuroscope.learning.experiments.base import (
    CHANGED,
    Findings,
    interval,
    option,
    p_text,
    per_culture,
    verdict_of,
)
from neuroscope.learning.statistics import compare, test_table

GAMES = {g.name: g for g in (DoubleSlit, QubitLock, Maze, Shapes, Food)}
PARTS = 5              # parts of a session in the results
KEPT_ANSWERS = 150     # trials at each end of a session for the classifier

FULL, PRAISE, SCOLD, RANDOM, NONE = (
    "contingent", "predictable only", "unpredictable only",
    "random feedback", "no feedback",
)
CONDITIONS = {
    FULL: "Orderly pulses after a success, noise after a failure.",
    PRAISE: "Orderly, predictable pulses after a success, nothing after a "
            "failure.",
    SCOLD: "Unpredictable noise after a failure, nothing after a success.",
    RANDOM: "As much of both as the contingent group gets, but at random.",
    NONE: "The game goes on without any feedback.",
}
Feedback = Callable[[np.ndarray, np.ndarray], np.ndarray]
RULES: dict[str, Feedback] = {
    FULL: lambda outcome, coin: outcome,
    PRAISE: lambda outcome, coin: np.where(outcome == GOOD, GOOD, 0),
    SCOLD: lambda outcome, coin: np.where(outcome == BAD, BAD, 0),
    RANDOM: lambda outcome, coin: np.where(outcome != 0, coin, 0),
    NONE: lambda outcome, coin: np.zeros_like(outcome),
}


@dataclass(frozen=True)
class RewardSettings:
    game: str = option(DoubleSlit.name, "Task", choices=tuple(GAMES))
    minutes: float = option(10.0, "Length of a session (minutes)", 1, 40)
    sessions: int = option(3, "Sessions", 1, 8)
    learning: float = option(
        0.005, "How much one feedback can change", 0.0, 0.05,
        "Zero gives a network that cannot learn.")
    kept: float = option(
        0.6, "Share of a change that survives a break", 0.0, 1.0,
        "Written into the simulated network. In the DishBrain study, living "
        "cultures seemed to start again in every session.")


@dataclass(frozen=True)
class Task:
    key: str = "reward"
    title: str = "Reward-Based Learning"
    question: str = ("Can feedback influence neuronal activity and improve "
                     "performance in a closed-loop task?")
    hypothesis: str = (
        "Cultures whose feedback depends on their own success improve more "
        "than cultures that get as much feedback at random.")
    control: str = ("Twin networks play the same game with random feedback, "
                    "with none, and with only one of the two kinds.")
    settings: type = RewardSettings
    main_measure: str = ("Improvement of the score, contingent against "
                         "random feedback")


REWARD = Task()


def play(
    s: RewardSettings, cultures: int, seed: int,
    progress: Callable[[float], None] = lambda share: None,
    conditions: tuple[str, ...] = tuple(CONDITIONS),
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """
    All groups play all sessions. ``contingent`` must be the first of the
    conditions, because random feedback copies how much it gets.

    Returns tables, and the first network of the contingent group in its first
    and last moments, for the replay.
    """
    kind = GAMES[s.game]
    steps = int(s.minutes * 60 / kind.step_s)
    total = steps * s.sessions
    tables: dict[str, list[pd.DataFrame]] = {
        n: [] for n in ("scores", "history", "repeats", "answers", "task")
    }
    share = np.full(total, 0.5)     # successes of the contingent group so far
    replay: dict[str, object] = {}
    for number, condition in enumerate(conditions):
        game = kind(cultures, np.random.default_rng([seed, 1]))
        culture = Culture(cultures, len(kind.moves),
                          np.random.default_rng([seed, 2]))
        untouched = culture.weights.copy()
        luck = np.random.default_rng([seed, 3, number])
        so_far = np.array([1.0, 2.0])
        repeats = _Repeats(cultures)
        length = min(steps // 3, int(24 / kind.step_s))
        if condition == FULL:
            replay = {"connections": {"before": _by_move(culture)},
                      "frames": {}}
        for session in range(s.sessions):
            if session:
                culture.weights = untouched + s.kept * (
                    culture.weights - untouched)
                culture.recent[:] = 0
            log = _Log(kind, cultures, steps)
            for step in range(steps):
                here = session * steps + step
                keep = condition == FULL and (
                    here < length or here >= total - length)
                picture = game.picture() if keep else None
                shown = game.answer if s.game == Shapes.name else None
                pulses = game.sense()
                spikes = culture.fire(pulses, kind.step_s)
                move = culture.decide(spikes)
                outcome = game.act(move)
                if condition == FULL:
                    so_far += [(outcome == GOOD).sum(), (outcome != 0).sum()]
                    share[here] = so_far[0] / so_far[1]
                coin = np.where(luck.random(cultures) < share[here], GOOD, BAD)
                feedback = RULES[condition](outcome, coin)
                culture.feel(feedback, s.learning)
                repeats.add(pulses, move, feedback)
                log.add(step, spikes, move, outcome, feedback, shown)
                if keep:
                    when = "before" if here < length else "after"
                    replay["frames"].setdefault(when, []).append({
                        "game": picture, "pulses": pulses[0].round(1).tolist(),
                        "spikes": spikes[0].tolist(), "move": int(move[0]),
                        "outcome": int(outcome[0]),
                    })
                if step % 500 == 0:
                    progress((number * total + here)
                             / (len(conditions) * total))
            for name, table in log.tables(session, s.minutes).items():
                tables[name].append(table.assign(group=condition))
        tables["repeats"].append(repeats.table().assign(group=condition))
        if s.game == Maze.name:
            tables["task"].append(pd.DataFrame({
                "culture": range(cultures), "targets": game.found,
                "bumps": game.bumps,
                "path_efficiency": 100 * np.divide(
                    game.shortest, game.walked, where=game.walked > 0,
                    out=np.full(cultures, np.nan)),
                "group": condition,
            }))
        if s.game == QubitLock.name:
            tables["task"].append(pd.DataFrame({
                "culture": range(cultures), "measured": game.measured,
                "opened": game.opened,
                "opened_percent": 100 * np.divide(
                    game.opened, game.measured, where=game.measured > 0,
                    out=np.full(cultures, np.nan)),
                "group": condition,
            }))
        if condition == FULL:
            replay["connections"]["after"] = _by_move(culture)
    progress(1.0)
    return ({n: pd.concat(t, ignore_index=True) for n, t in tables.items()
             if t}, replay)


def _by_move(culture: Culture) -> np.ndarray:
    shape = (len(SENSE), culture.moves, culture.size)
    return culture.weights[0].reshape(shape).mean(axis=2)


class _Repeats:
    """
    Is a move repeated more often after a good signal than after a bad one?

    Looks at the next time that the same sense is the strongest. Only random
    feedback answers the question cleanly. With honest feedback, good signals
    follow moves that the network prefers anyway.
    """

    def __init__(self, count: int) -> None:
        self.rows = np.arange(count)
        self.move = np.full((count, len(SENSE)), -1)
        self.signal = np.zeros((count, len(SENSE)), int)
        self.seen = np.zeros((count, 2))
        self.same = np.zeros((count, 2))

    def add(self, pulses: np.ndarray, move: np.ndarray,
            feedback: np.ndarray) -> None:
        sense = pulses.argmax(axis=1)
        signal = self.signal[self.rows, sense]
        known = (signal != 0) & (pulses.max(axis=1) > 0)
        kind = (signal > 0).astype(int)
        np.add.at(self.seen, (self.rows[known], kind[known]), 1)
        again = known & (self.move[self.rows, sense] == move)
        np.add.at(self.same, (self.rows[again], kind[again]), 1)
        self.move[self.rows, sense] = move
        self.signal[self.rows, sense] = feedback

    def table(self) -> pd.DataFrame:
        share = 100 * np.divide(self.same, self.seen, where=self.seen >= 10,
                                out=np.full(self.seen.shape, np.nan))
        return pd.DataFrame({
            "culture": self.rows, "after_bad": share[:, 0],
            "after_good": share[:, 1], "difference": share[:, 1] - share[:, 0],
        })


class _Log:
    """What one group did in one session."""

    def __init__(self, kind: type, count: int, steps: int) -> None:
        self.kind, self.count, self.steps = kind, count, steps
        self.good = np.zeros((PARTS, count))
        self.all = np.zeros((PARTS, count))
        self.spikes = np.zeros((PARTS, count))
        self.margin = np.zeros((PARTS, count))
        self.outcomes: list[tuple[int, int, int]] = []
        self.kept: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            "start": [], "end": []}

    def add(self, step: int, spikes: np.ndarray, move: np.ndarray,
            outcome: np.ndarray, feedback: np.ndarray,
            shown: np.ndarray | None) -> None:
        part = step * PARTS // self.steps
        self.good[part] += outcome == GOOD
        self.all[part] += outcome != 0
        self.spikes[part] += spikes.sum(axis=1)
        moves = len(self.kind.moves)
        counts = np.sort(spikes.reshape(self.count, moves, -1).sum(axis=2))
        self.margin[part] += counts[:, -1] - counts[:, -2]
        if outcome[0]:
            self.outcomes.append((step, int(outcome[0]), int(feedback[0])))
        if shown is not None:
            if step < KEPT_ANSWERS:
                self.kept["start"].append((spikes.copy(), shown.copy()))
            elif step >= self.steps - KEPT_ANSWERS:
                self.kept["end"].append((spikes.copy(), shown.copy()))

    def tables(self, session: int, minutes: float) -> dict[str, pd.DataFrame]:
        part, culture = np.mgrid[:PARTS, :self.count]
        step_s, per_part = self.kind.step_s, self.steps / PARTS
        electrodes = sum(map(len, motor_groups(len(self.kind.moves))))
        found = {"scores": pd.DataFrame({
            "session": session + 1, "part": part.ravel(),
            "culture": culture.ravel(),
            "minute": ((session + (part.ravel() + 0.5) / PARTS) * minutes),
            "score": (100 * np.divide(
                self.good, self.all, where=self.all > 0,
                out=np.full(self.good.shape, np.nan))).ravel(),
            "trials": self.all.ravel().astype(int),
            "rate_hz": (self.spikes / per_part / step_s
                        / electrodes).ravel(),
            "margin": (self.margin / per_part).ravel(),
        })}
        found["history"] = pd.DataFrame(
            [(session + 1, n + 1, step * step_s, outcome, feedback)
             for n, (step, outcome, feedback) in enumerate(self.outcomes)],
            columns=["session", "trial", "time_s", "outcome", "feedback"],
        ).assign(culture=0)
        rows = []
        for when, kept in self.kept.items():
            for c in range(self.count) if kept else ():
                data = np.array([spikes[c] for spikes, _ in kept])
                labels = np.array([shown[c] for _, shown in kept])
                try:
                    decoded = decode(data, labels, shuffles=0)
                except ValueError:
                    continue
                rows.append((session + 1, when, c, 100 * decoded.accuracy))
        if rows:
            found["answers"] = pd.DataFrame(
                rows, columns=["session", "when", "culture", "accuracy"])
        return found


def conclude(tables: dict[str, pd.DataFrame], s: RewardSettings,
             paired: bool = True) -> Findings:
    """Did the score rise more with honest feedback than with random?"""
    scores = tables["scores"].assign(
        place=lambda t: t["session"] * PARTS + t["part"])
    first, last = scores["place"].min(), scores["place"].max()

    def level(group: str, place: int) -> pd.Series:
        return per_culture(scores, "score", group, place=place)

    gain = {g: level(g, last) - level(g, first) for g in CONDITIONS}
    rows = [
        compare(f"Improvement, {FULL} against {other}", gain[FULL],
                gain[other], paired)
        for other in (RANDOM, NONE, PRAISE, SCOLD)
    ]
    rows.append(compare(
        "Same move again, after a good against after a bad signal, random "
        "feedback", per_culture(tables["repeats"], "difference", RANDOM)))
    tests = test_table(rows)
    # The claim is only about feedback if the network beats both controls.
    verdict = verdict_of(tests, True)
    if verdict == CHANGED and tests.iloc[1]["low"] <= 0 < tests.iloc[1]["high"]:
        verdict = "unclear"
    game = GAMES[s.game]
    name = game.score_name.lower()
    numbers = {
        "Contingent, start": f"{level(FULL, first).mean():.0f}%",
        "Contingent, end": f"{level(FULL, last).mean():.0f}%",
        "Random feedback, end": f"{level(RANDOM, last).mean():.0f}%",
        "No feedback, end": f"{level(NONE, last).mean():.0f}%",
    }
    main = tests.iloc[0]
    text = (
        f"With contingent feedback, {name} went from "
        f"{level(FULL, first).mean():.0f}% to {level(FULL, last).mean():.0f}%. "
        f"That improvement was larger than with random feedback by "
        f"{interval(main, ' points')}, {p_text(main['p_corrected'])}."
        if main["difference"] > 0 else
        f"With contingent feedback, {name} went from "
        f"{level(FULL, first).mean():.0f}% to {level(FULL, last).mean():.0f}%, "
        "which is no larger improvement than with random feedback "
        f"({interval(main, ' points')}, {p_text(main['p_corrected'])})."
    )
    return Findings(
        verdict, text, numbers, tests,
        "This is a simulated task played by a simulated network. The program "
        "changes the connections after each feedback by a fixed rule, so the "
        "improvement is algorithmic. Whether such feedback reinforces "
        "anything in living cells is a separate question, and calling it a "
        "reward does not answer it.",
    )
