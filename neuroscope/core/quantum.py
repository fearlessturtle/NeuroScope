"""
Physics of the two quantum games: double slit and qubit.

Slit sizes from Bach et al. 2013. Chances follow the Born rule.
"""

from __future__ import annotations

from functools import cache

import numpy as np

SLIT_NM, APART_NM = 50.0, 280.0
ELECTRON_EV = 600.0
ZONES = 8              # a quarter stripe each
SCREEN = 1.0           # stripes to either side


def wavelength_nm(energy_ev: float = ELECTRON_EV) -> float:
    """De Broglie wavelength of an electron, without relativity."""
    # h / sqrt(2 m e), in nm * sqrt(eV)
    return 1.226426 / np.sqrt(energy_ev)


def pattern(x: np.ndarray, watched: float = 0.0) -> np.ndarray:
    """Chance of landing at ``x``, relative to the brightest place.

    ``x`` counts in stripes from the middle. The stripes keep the contrast
    ``sqrt(1 - watched**2)``, the most that quantum physics allows (Englert
    1996).
    """
    if not 0 <= watched <= 1:
        raise ValueError("Knowledge of the path goes from 0 to 1.")
    x = np.asarray(x, float)
    one_slit = np.sinc(x * SLIT_NM / APART_NM) ** 2
    contrast = np.sqrt(1 - watched ** 2)
    return one_slit * (1 + contrast * np.cos(2 * np.pi * x)) / 2


@cache
def _steps(watched: float) -> tuple[np.ndarray, np.ndarray]:
    edge = np.linspace(-SCREEN, SCREEN, 4001)
    middle = (edge[1:] + edge[:-1]) / 2
    share = np.concatenate([[0.0], np.cumsum(pattern(middle, watched))])
    return share / share[-1], edge


def land(random: np.random.Generator, shape: tuple[int, ...],
         watched: float = 0.0) -> np.ndarray:
    """Where electrons land, for those that reach the screen."""
    share, edge = _steps(watched)
    return np.interp(random.random(shape), share, edge)


def zones(x: np.ndarray) -> np.ndarray:
    """How many electrons landed in each zone. The last axis is counted."""
    place = np.clip(((x + SCREEN) / (2 * SCREEN) * ZONES).astype(int), 0,
                    ZONES - 1)
    return (place[..., None] == np.arange(ZONES)).sum(axis=-2)


@cache
def best_score(electrons: int, tries: int = 100_000) -> float:
    """Percent of right answers that nobody can beat on average.

    A few electrons can look like stripes by chance.
    """
    random = np.random.default_rng(0)
    edge = np.linspace(-SCREEN, SCREEN, ZONES + 1)
    chance = {}
    for watched in (0.0, 1.0):
        share, at = _steps(watched)
        chance[watched] = np.diff(np.interp(edge, at, share))
    lead = np.log(chance[0.0] / chance[1.0])
    right = [
        ((random.multinomial(electrons, chance[w], tries) @ lead > 0)
         == (w == 0.0)).mean() for w in (0.0, 1.0)
    ]
    return float(100 * np.mean(right))


def chance_up(angle_deg: np.ndarray | float) -> np.ndarray:
    """Born rule: chance that a qubit at this angle from up answers up."""
    return np.cos(np.radians(np.asarray(angle_deg, float)) / 2) ** 2


def measure(random: np.random.Generator, angle_deg: np.ndarray
            ) -> np.ndarray:
    """True where the answer is up."""
    chance = chance_up(angle_deg)
    return random.random(chance.shape) < chance
