"""
An artificial neural network that learns the sonata, written from scratch.

A recurrent layer with three outputs: the next triplet note, the next
bass chord and the next note of the tune. Forward pass, backpropagation
through time and the Adam optimizer are all here, in NumPy.

It has nothing to do with nerve cells but the name. It reads twelve bars
again and again, so it knows one piece and nothing else about music.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from neuroscope.learning.piano import score

HEADS = ("hand", "bass", "tune")
HIDDEN = 40
PASSES = 400
DROP = 0.1        # share of inputs hidden from it while it learns
Weights = dict[str, np.ndarray]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Words:
    """What each output can say, and the sonata in these words."""

    hand: tuple[int, ...]
    bass: tuple[tuple[int, ...], ...]
    tune: tuple[int, ...]
    piece: np.ndarray            # step x head

    @classmethod
    def of_the_sonata(cls) -> "Words":
        parts = (score.right_hand(), score.bass(), score.tune())
        words = [tuple(sorted(set(p))) for p in parts]
        piece = np.array([[w.index(x) for x in p]
                          for w, p in zip(words, parts)]).T
        return cls(*words, piece)

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(len(getattr(self, h)) for h in HEADS)

    def inputs(self, before: np.ndarray, step: np.ndarray) -> np.ndarray:
        """The last note of each part, and the place in the bar."""
        parts = [np.eye(n)[before[..., i]] for i, n in enumerate(self.sizes)]
        return np.concatenate([*parts, np.eye(score.BAR)[step % score.BAR]],
                              axis=-1)


def start(words: Words, hidden: int, rng: np.random.Generator) -> Weights:
    into = sum(words.sizes) + score.BAR
    weights = {
        "in": rng.normal(0, 1 / np.sqrt(into), (into, hidden)),
        "again": 0.9 * np.linalg.qr(rng.normal(size=(hidden, hidden)))[0],
        "bias": np.zeros(hidden),
    }
    for head, size in zip(HEADS, words.sizes):
        weights[f"{head}_out"] = rng.normal(0, 1 / np.sqrt(hidden),
                                            (hidden, size))
        weights[f"{head}_bias"] = np.zeros(size)
    return weights


def learn_from(w: Weights, x: np.ndarray, y: np.ndarray
               ) -> tuple[float, Weights]:
    """Error on one stretch of music, and its slope for every weight.

    ``x`` is time x batch x input, ``y`` is time x batch x head.
    """
    steps, batch = x.shape[:2]
    states = np.zeros((steps + 1, batch, len(w["bias"])))
    for t in range(steps):
        states[t + 1] = np.tanh(x[t] @ w["in"] + states[t] @ w["again"]
                                + w["bias"])
    slope = {k: np.zeros_like(v) for k, v in w.items()}
    error, back = 0.0, np.zeros_like(states[1:])
    for i, head in enumerate(HEADS):
        p = _softmax(states[1:] @ w[f"{head}_out"] + w[f"{head}_bias"])
        right = np.take_along_axis(p, y[..., i:i + 1], axis=-1)
        error -= np.log(right + 1e-12).mean()
        d = p.copy()
        np.put_along_axis(d, y[..., i:i + 1], right - 1, axis=-1)
        d /= steps * batch
        slope[f"{head}_out"] = np.einsum("tbh,tbo->ho", states[1:], d)
        slope[f"{head}_bias"] = d.sum(axis=(0, 1))
        back += d @ w[f"{head}_out"].T
    # and back through time
    later = np.zeros((batch, len(w["bias"])))
    for t in range(steps - 1, -1, -1):
        here = (back[t] + later) * (1 - states[t + 1] ** 2)
        slope["in"] += x[t].T @ here
        slope["again"] += states[t].T @ here
        slope["bias"] += here.sum(axis=0)
        later = here @ w["again"].T
    return float(error), slope


@dataclass(frozen=True)
class Composer:
    """A network that has learned."""

    words: Words
    weights: Weights
    errors: tuple[float, ...] = ()

    def step(self, state: np.ndarray, before: np.ndarray, step: int
             ) -> tuple[np.ndarray, list[np.ndarray]]:
        w = self.weights
        state = np.tanh(self.words.inputs(before, np.array(step)) @ w["in"]
                        + state @ w["again"] + w["bias"])
        return state, [_softmax(state @ w[f"{h}_out"] + w[f"{h}_bias"])
                       for h in HEADS]

    def accuracy(self) -> dict[str, float]:
        """How often its first choice is the sonata's next note, in percent."""
        piece, state = self.words.piece, np.zeros(len(self.weights["bias"]))
        right = np.zeros(len(HEADS))
        for t in range(2 * len(piece)):      # the first round warms it up
            state, chances = self.step(
                state, piece[(t - 1) % len(piece)], t % len(piece))
            if t >= len(piece):
                right += [c.argmax() == piece[t % len(piece), i]
                          for i, c in enumerate(chances)]
        return dict(zip(HEADS, (100 * right / len(piece)).tolist()))

    def compose(self, bars: int = 16, freedom: float = 1.0, seed: int = 1
                ) -> np.ndarray:
        """New music, step x head. More freedom means bolder choices."""
        if not 1 <= bars <= 64:
            raise ValueError("Ask for 1 to 64 bars.")
        if not 0.1 <= freedom <= 3:
            raise ValueError("The freedom lies between 0.1 and 3.")
        rng = np.random.default_rng(seed)
        state = np.zeros(len(self.weights["bias"]))
        before, found = self.words.piece[-1], []
        for t in range(bars * score.BAR):
            state, chances = self.step(state, before, t)
            before = np.array([
                rng.choice(len(c), p=_softmax(np.log(c + 1e-12) / freedom))
                for c in chances
            ])
            found.append(before)
        return np.array(found)

    def notes(self, music: np.ndarray) -> list[tuple[float, float, int, str]]:
        """Start and length in seconds, MIDI number and part of every note."""
        found = []
        words = [getattr(self.words, h) for h in HEADS]
        for i, head in enumerate(HEADS):
            starts = [t for t in range(len(music))
                      if head == "hand" or words[i][music[t, i]]]
            for t, end in zip(starts, [*starts[1:], len(music)]):
                chord = words[i][music[t, i]]
                for note in chord if head == "bass" else (chord,):
                    found.append((t * score.STEP_S,
                                  (end - t) * score.STEP_S, note, head))
        return sorted(found)

    def new_bars(self, music: np.ndarray) -> float:
        """Share of bars that are not in the sonata, in percent."""
        def cut(x: np.ndarray) -> list[bytes]:
            return [x[i:i + score.BAR].astype(int).tobytes()
                    for i in range(0, len(x), score.BAR)]
        known, made = set(cut(self.words.piece)), cut(music)
        return 100 * sum(bar not in known for bar in made) / len(made)

    def to_json(self) -> str:
        return json.dumps({
            "hand": self.words.hand, "bass": self.words.bass,
            "tune": self.words.tune, "last": self.words.piece[-1].tolist(),
            "weights": {k: v.round(3).tolist()
                        for k, v in self.weights.items()},
        }, separators=(",", ":"))


def train(passes: int = PASSES, hidden: int = HIDDEN, seed: int = 1,
          progress: Callable[[float], None] = lambda share: None) -> Composer:
    """Read the sonata ``passes`` times, from many places at once."""
    if not 1 <= passes <= 5000:
        raise ValueError("Use 1 to 5,000 passes.")
    if not 4 <= hidden <= 256:
        raise ValueError("Use 4 to 256 hidden units.")
    rng = np.random.default_rng(seed)
    words = Words.of_the_sonata()
    w = start(words, hidden, rng)
    mean, spread = ({k: np.zeros_like(v) for k, v in w.items()}
                    for _ in range(2))
    piece, errors = words.piece, []
    length, batch = 4 * score.BAR, len(piece) // score.BAR
    for n in range(1, passes + 1):
        begin = rng.integers(0, len(piece), batch)
        place = (begin + np.arange(length)[:, None]) % len(piece)
        x = words.inputs(piece[place - 1], place)
        x[..., :-score.BAR] *= (
            rng.random((length, batch, sum(words.sizes))) >= DROP)
        error, slope = learn_from(w, x, piece[place])
        size = np.sqrt(sum((s ** 2).sum() for s in slope.values()))
        for k, s in slope.items():
            s = s / max(1.0, size)
            mean[k] = 0.9 * mean[k] + 0.1 * s
            spread[k] = 0.999 * spread[k] + 0.001 * s ** 2
            w[k] = w[k] - 0.01 * (mean[k] / (1 - 0.9 ** n)) / (
                np.sqrt(spread[k] / (1 - 0.999 ** n)) + 1e-8)
        errors.append(error)
        progress(n / passes)
    return Composer(words, w, tuple(errors))
