"""
Quantum physics of the two quantum games: textbook formulas and nothing else.

**Double slit.** Electrons fly through two slits, one at a time. Each lands in
one spot. Many together form stripes, but only if nothing in the world records
which slit each one took. The slits have the size of a real experiment (Bach
et al. 2013: 50 nm wide, 280 nm apart, electrons of 600 eV).

**Qubit.** A quantum system with two answers, up and down. Its state is an
angle. A measurement gives one of the two answers by chance, and afterwards the
state is that answer.

The chances come from the Born rule and the electrons and answers from random
numbers. The networks that play the games are ordinary, and so are neurons:
nothing here says that cells use quantum physics.
"""

from __future__ import annotations

from functools import cache

import numpy as np

SLIT_NM, APART_NM = 50.0, 280.0
ELECTRON_EV = 600.0
ZONES = 8              # parts of the screen, each a quarter of a stripe wide
SCREEN = 1.0           # the screen shows this many stripes to either side


def wavelength_nm(energy_ev: float = ELECTRON_EV) -> float:
    """De Broglie wavelength of an electron, without relativity."""
    # h / sqrt(2 m e) in nm times the square root of eV.
    return 1.226426 / np.sqrt(energy_ev)


def pattern(x: np.ndarray, watched: float = 0.0) -> np.ndarray:
    """
    Chance of landing at ``x``, relative to the brightest place.

    ``x`` counts in stripes from the middle. ``watched`` is how well the path
    is known, from 0 (not at all) to 1 (for sure). The stripes keep the
    contrast ``sqrt(1 - watched**2)``, the most that quantum physics allows
    (Englert 1996).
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
    """
    Percent of right answers that nobody can beat on average.

    A few electrons can look like stripes by chance. The best player knows the
    two patterns and always names the more likely one. Found by playing.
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
