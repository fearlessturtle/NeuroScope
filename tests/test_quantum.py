"""The physics of the quantum games, against known results."""

import numpy as np
import pytest

from neuroscope.core import quantum


def test_the_wavelength_of_the_electrons():
    h, m, e = 6.62607015e-34, 9.1093837e-31, 1.602176634e-19
    expected = h / np.sqrt(2 * m * 600 * e) * 1e9
    assert quantum.wavelength_nm(600) == pytest.approx(expected, rel=1e-5)


def test_stripes_are_the_square_of_two_added_waves():
    x = np.linspace(-1, 1, 201)
    # Two slits, half a distance to either side of the middle.
    one = np.sinc(x * quantum.SLIT_NM / quantum.APART_NM)
    both = one * (np.exp(1j * np.pi * x) + np.exp(-1j * np.pi * x)) / 2
    assert np.allclose(quantum.pattern(x), abs(both) ** 2)
    # Watched: the chances add up instead of the waves. No stripes.
    assert np.allclose(quantum.pattern(x, 1.0), one ** 2 / 2)


@pytest.mark.parametrize("watched", [0.0, 0.3, 0.6, 0.8, 1.0])
def test_path_and_stripes_share_one_budget(watched):
    x = np.array([0.0, 0.5])
    envelope = np.sinc(x * quantum.SLIT_NM / quantum.APART_NM) ** 2
    bright, dark = quantum.pattern(x, watched) / envelope
    contrast = (bright - dark) / (bright + dark)
    assert contrast ** 2 + watched ** 2 == pytest.approx(1)


@pytest.mark.parametrize("watched", [0.0, 0.5, 1.0])
def test_electrons_land_with_the_expected_chance(watched):
    landed = quantum.land(np.random.default_rng(0), (200_000,), watched)
    counts, edge = np.histogram(landed, 50, (-1, 1))
    share = quantum.pattern((edge[1:] + edge[:-1]) / 2, watched)
    assert np.allclose(counts / counts.sum(), share / share.sum(), atol=0.002)
    assert quantum.zones(landed).sum() == len(landed)


def test_nobody_can_be_better_than_the_best_score():
    few, many = quantum.best_score(4), quantum.best_score(40)
    assert 60 < few < quantum.best_score(12) < many < 100
    # The simplest good rule: 9 or more of 12 electrons on bright zones.
    random = np.random.default_rng(3)
    right = []
    for watched in (0.0, 1.0):
        zones = quantum.zones(quantum.land(random, (50_000, 12), watched))
        stripes = zones[:, [0, 3, 4, 7]].sum(1) >= 9
        right.append((stripes == (watched == 0)).mean())
    rule = 100 * np.mean(right)
    assert rule - 0.5 < quantum.best_score(12) < rule + 2


def test_the_qubit_follows_the_born_rule():
    assert np.allclose(quantum.chance_up([0, 90, 180, 360]), [1, 0.5, 0, 1])
    up = quantum.measure(np.random.default_rng(0), np.full(100_000, 45.0))
    assert up.mean() == pytest.approx((1 + np.sqrt(0.5)) / 2, abs=0.005)


def test_impossible_knowledge_is_refused():
    with pytest.raises(ValueError):
        quantum.pattern(np.zeros(1), 1.5)
