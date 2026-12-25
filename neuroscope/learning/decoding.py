"""
Can the responses tell which stimulus was given?

A nearest-mean classifier: the mean response to each stimulus is learned from
one part of the trials, and every other trial is given to the closest mean.
Counts enter as square roots, which evens out their variance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Decoded:
    accuracy: float            # share of trials given to the right stimulus
    chance: float              # one over the number of stimuli
    p_value: float             # share of shuffled labels that do as well
    confusion: np.ndarray      # shown x answered, shares of each row
    names: tuple[str, ...]


def _folds(labels: np.ndarray, folds: int, random: np.random.Generator
           ) -> np.ndarray:
    """Spread every label evenly over the folds."""
    fold = np.empty(len(labels), dtype=int)
    for value in np.unique(labels):
        rows = random.permutation(np.flatnonzero(labels == value))
        fold[rows] = np.arange(len(rows)) % folds
    return fold


def _answers(data: np.ndarray, labels: np.ndarray, count: int,
             fold: np.ndarray) -> np.ndarray:
    answers = np.empty(len(labels), dtype=int)
    for f in np.unique(fold):
        test = fold == f
        shown = np.eye(count)[labels[~test]]
        means = shown.T @ data[~test] / np.maximum(
            shown.sum(axis=0), 1)[:, None]
        # |x - m|^2 without the part that is the same for every mean.
        far = (means ** 2).sum(axis=1) - 2 * data[test] @ means.T
        answers[test] = far.argmin(axis=1)
    return answers


def decode(
    counts: np.ndarray, labels: np.ndarray, folds: int = 5,
    shuffles: int = 200, seed: int = 0,
) -> Decoded:
    """
    Cross-validated accuracy, with a test against shuffled labels.

    ``counts`` has one row per trial. Each stimulus needs at least ``folds``
    trials, and the trials of a stimulus should be spread over time. Otherwise
    slow drift can be mistaken for a difference between stimuli.
    """
    data = np.sqrt(np.asarray(counts, float).reshape(len(counts), -1))
    names, codes, many = np.unique(
        np.asarray(labels), return_inverse=True, return_counts=True
    )
    if len(names) < 2:
        raise ValueError("At least two different stimuli are needed.")
    if folds < 2 or many.min() < folds:
        raise ValueError(f"Every stimulus needs at least {max(2, folds)} "
                         "trials.")
    random = np.random.default_rng(seed)
    fold = _folds(codes, folds, random)
    answers = _answers(data, codes, len(names), fold)
    accuracy = float(np.mean(answers == codes))
    better = 0
    for _ in range(shuffles):
        mixed = random.permutation(codes)
        better += np.mean(
            _answers(data, mixed, len(names), fold) == mixed
        ) >= accuracy
    confusion = np.zeros((len(names), len(names)))
    np.add.at(confusion, (codes, answers), 1)
    return Decoded(
        accuracy, 1 / len(names),
        (better + 1) / (shuffles + 1) if shuffles else float("nan"),
        confusion / confusion.sum(axis=1, keepdims=True),
        tuple(map(str, names)),
    )
