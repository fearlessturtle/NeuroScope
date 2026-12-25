"""
Statistics of the lab. One culture is one observation.

Trials, spikes and electrodes of one culture are not independent, so counting
them as observations would make almost any difference look certain. Every
function here takes one number for each culture.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

SHUFFLES = 9_999
COLUMNS = ["comparison", "cultures", "mean", "sd", "difference", "low", "high",
           "effect_size", "p_value", "p_corrected"]


def describe(values: Iterable[float], level: float = 0.95) -> dict[str, float]:
    """Mean, SD, and the confidence interval of the mean (t distribution)."""
    x = np.asarray(list(values), float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict.fromkeys(("mean", "sd", "low", "high"), np.nan) | {"n": 0}
    mean = float(x.mean())
    if len(x) < 2:
        return {"mean": mean, "sd": np.nan, "low": np.nan, "high": np.nan,
                "n": 1}
    sd = float(x.std(ddof=1))
    half = stats.t.ppf((1 + level) / 2, len(x) - 1) * sd / np.sqrt(len(x))
    return {"mean": mean, "sd": sd, "low": mean - half, "high": mean + half,
            "n": len(x)}


def percent_change(value: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Change in percent of the baseline. NaN where the baseline is not > 0."""
    value, baseline = np.asarray(value, float), np.asarray(baseline, float)
    return 100 * np.divide(
        value - baseline, baseline, where=baseline > 0,
        out=np.full(np.broadcast(value, baseline).shape, np.nan),
    )


def _small(n: int) -> float:
    """Correction of the effect size for few cultures (Hedges)."""
    return 1 - 3 / (4 * n - 1) if n > 1 else np.nan


def sign_flip(differences: np.ndarray, seed: int = 0) -> float:
    """
    Two-sided permutation test that the mean difference is zero.

    If nothing differs, each difference could as well have the other sign.
    All combinations are tried for up to 13 cultures, else 9,999 random ones.
    """
    x = np.asarray(differences, float)
    if len(x) < 2:
        return np.nan
    if len(x) <= 13:
        signs = np.array(list(product((1, -1), repeat=len(x))))
        extra = 0
    else:
        signs = np.random.default_rng(seed).choice((1, -1), (SHUFFLES, len(x)))
        extra = 1
    size = np.abs(signs @ x)
    hits = np.count_nonzero(size >= abs(x.sum()) - 1e-9 * np.abs(x).sum())
    return float((hits + extra) / (len(signs) + extra))


def shuffle_groups(a: np.ndarray, b: np.ndarray, seed: int = 0) -> float:
    """Two-sided permutation test for two groups of different cultures."""
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.concatenate([a, b])
    random = np.random.default_rng(seed)
    order = random.permuted(
        np.tile(np.arange(len(pooled)), (SHUFFLES, 1)), axis=1
    )
    mixed = pooled[order]
    size = np.abs(mixed[:, :len(a)].mean(axis=1) - mixed[:, len(a):].mean(axis=1))
    hits = np.count_nonzero(size >= abs(a.mean() - b.mean()) - 1e-12)
    return float((hits + 1) / (SHUFFLES + 1))


def compare(
    name: str, first: pd.Series, second: pd.Series | None = None,
    paired: bool = True,
) -> dict[str, object]:
    """
    ``first`` against ``second``, or against zero.

    Paired values belong together by their index, such as a culture before
    and after, or a treated culture and its simulated twin. The effect size is
    the mean difference divided by its SD (paired) or by the pooled SD
    (Hedges g), corrected for few cultures.
    """
    a = first.dropna()
    if second is None or paired:
        x = (a if second is None else (first - second).dropna()).to_numpy(float)
        found = describe(x)
        n, low, high = found["n"], found["low"], found["high"]
        difference = found["mean"]
        effect = (difference / found["sd"] * _small(n)
                  if n > 1 and found["sd"] > 1e-12 else np.nan)
        p = sign_flip(x)
    else:
        x, y = a.to_numpy(float), second.dropna().to_numpy(float)
        n = len(x) + len(y)
        difference = (
            float(x.mean() - y.mean()) if len(x) and len(y) else np.nan
        )
        low = high = effect = np.nan
        if len(x) > 1 and len(y) > 1:
            pooled = np.sqrt(
                ((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1))
                / (n - 2)
            )
            if pooled > 1e-12:
                effect = difference / pooled * (1 - 3 / (4 * n - 9))
                interval = stats.ttest_ind(
                    x, y, equal_var=False
                ).confidence_interval()
                low, high = float(interval.low), float(interval.high)
        p = shuffle_groups(x, y)
    own = describe(a)
    return {
        "comparison": name, "cultures": n, "mean": own["mean"],
        "sd": own["sd"], "difference": difference, "low": low, "high": high,
        "effect_size": effect, "p_value": p,
    }


def holm(p_values: Iterable[float]) -> np.ndarray:
    """Correct p-values for the number of tests (Holm, 1979)."""
    p = np.asarray(list(p_values), float)
    result = np.full(len(p), np.nan)
    known = np.flatnonzero(np.isfinite(p))
    highest = 0.0
    for rank, place in enumerate(known[np.argsort(p[known], kind="stable")]):
        highest = max(highest, min(1.0, (len(known) - rank) * p[place]))
        result[place] = highest
    return result


def test_table(rows: list[dict[str, object]]) -> pd.DataFrame:
    """
    Comparisons with their corrected p-values.

    The first one is the main comparison. It was chosen before the data, so
    it stands alone. The others are corrected for their number.
    """
    table = pd.DataFrame(rows)
    table["p_corrected"] = [
        table["p_value"].iloc[0], *holm(table["p_value"].iloc[1:])
    ]
    return table[COLUMNS]


test_table.__test__ = False    # not a test of pytest


def ratio_interval(
    top: np.ndarray, bottom: np.ndarray, shuffles: int = 5_000, seed: int = 0
) -> tuple[float, float, float]:
    """
    Ratio of two means over the same cultures, with a 95% bootstrap interval.

    The interval is NaN when the lower mean may be zero, because a share of
    nothing has no meaning.
    """
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    keep = np.isfinite(top) & np.isfinite(bottom)
    top, bottom = top[keep], bottom[keep]
    if len(top) < 3:
        return np.nan, np.nan, np.nan
    rows = np.random.default_rng(seed).integers(0, len(top), (shuffles, len(top)))
    below = bottom[rows].mean(axis=1)
    if np.quantile(below, 0.025) <= 0 <= np.quantile(below, 0.975):
        return np.nan, np.nan, np.nan
    low, high = np.quantile(top[rows].mean(axis=1) / below, [0.025, 0.975])
    return float(top.mean() / bottom.mean()), float(low), float(high)
