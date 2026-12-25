"""Dimensionality reduction, clustering and unusual periods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from neuroscope.core.signal_processing import (
    MAD_TO_SD,
    as_matrix,
    normalize,
)


@dataclass
class Components:
    """
    ``scores`` has one row per time point, ``loadings`` one row per channel.
    ``explained`` is the share of variance of every component.
    """

    scores: np.ndarray
    loadings: pd.DataFrame
    explained: np.ndarray

    @property
    def effective_dimension(self) -> float:
        """
        Participation ratio: 1 if a single component holds all variance, and
        the number of channels if it is spread evenly.
        """
        return float(1 / np.sum(self.explained ** 2))


def principal_components(
    activity: np.ndarray,
    channel_ids: list[int],
    count: int = 3,
    standardize: bool = True,
) -> Components:
    """
    Principal component analysis of activity (time points x channels).

    Finds the few patterns across channels that vary most over time. It
    assumes linear patterns and is sensitive to outliers. ``standardize``
    stops the most active channels from dominating. The sign of a component
    is arbitrary; here its largest loading is positive.
    """
    data = as_matrix(activity)
    if data.shape[0] < 3 or data.shape[1] < 2:
        raise ValueError("PCA needs at least 3 time points and 2 channels.")
    data = normalize(data) if standardize else data - data.mean(axis=0)
    if not np.any(data):
        raise ValueError("No channel varies over time.")

    left, size, right = np.linalg.svd(data, full_matrices=False)
    count = min(count, len(size))
    signs = np.sign(right[np.arange(len(right)), np.abs(right).argmax(axis=1)])
    signs[signs == 0] = 1
    names = [f"PC{n + 1}" for n in range(count)]
    return Components(
        scores=(left * size * signs)[:, :count],
        loadings=pd.DataFrame(
            (right * signs[:, None])[:count].T,
            index=pd.Index(channel_ids, name="channel"),
            columns=names,
        ),
        explained=size ** 2 / np.sum(size ** 2),
    )


def silhouette(points: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette: near 1 for clear clusters, near 0 for none."""
    groups = np.unique(labels)
    if len(groups) < 2 or len(groups) >= len(points):
        return float("nan")
    distance = cdist(points, points)
    mean = np.column_stack([
        distance[:, labels == g].sum(axis=1) for g in groups
    ])
    sizes = np.array([(labels == g).sum() for g in groups])
    own = np.searchsorted(groups, labels)
    rows = np.arange(len(points))
    alone = sizes[own] == 1
    inside = mean[rows, own] / np.maximum(sizes[own] - 1, 1)
    outside = mean / sizes
    outside[rows, own] = np.inf
    nearest = outside.min(axis=1)
    top = np.maximum(inside, nearest)
    score = np.divide(
        nearest - inside, top, out=np.zeros(len(points)), where=top > 0
    )
    score[alone] = 0
    return float(score.mean())


MAX_CLUSTER_POINTS = 3_000


def cluster_activity(
    scores: np.ndarray, clusters: int | None = None, seed: int = 0
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Group similar time points with k-means.

    With ``clusters=None``, 2 to 8 are tried and the highest silhouette is
    used. K-means always returns groups, also in data that has none, so a
    silhouette below about 0.25 means there is no clear structure. It favours
    round groups of similar size. Returns labels and the scores tried.
    """
    points = as_matrix(scores)
    if clusters is not None and not 2 <= clusters < len(points):
        raise ValueError("Choose at least 2 clusters, and fewer than points.")
    if len(points) < 10:
        raise ValueError("Clustering needs at least 10 time points.")
    if len(np.unique(points, axis=0)) < 3:
        raise ValueError("Activity does not vary enough to cluster.")

    random = np.random.default_rng(seed)
    sample = (
        np.sort(random.choice(len(points), MAX_CLUSTER_POINTS, replace=False))
        if len(points) > MAX_CLUSTER_POINTS else np.arange(len(points))
    )
    options = (
        [clusters] if clusters else range(2, min(8, len(points) - 1) + 1)
    )
    best: tuple[float, np.ndarray] | None = None
    tried = []
    for number in options:
        runs = []
        for _ in range(5):
            centres, labels = kmeans2(
                points, number, minit="++", seed=random,
                missing="warn", iter=50,
            )
            spread = np.sum((points - centres[labels]) ** 2)
            runs.append((spread, labels))
        labels = min(runs, key=lambda run: run[0])[1]
        score = silhouette(points[sample], labels[sample])
        tried.append({"clusters": number, "silhouette": score})
        value = score if np.isfinite(score) else -1.0
        if best is None or value > best[0]:
            best = value, labels
    assert best is not None

    groups, counts = np.unique(best[1], return_counts=True)
    order = groups[np.argsort(-counts, kind="stable")]
    renumber = {old: new for new, old in enumerate(order)}
    return np.array([renumber[g] for g in best[1]]), pd.DataFrame(tried)


def unusual_periods(
    activity: np.ndarray,
    channel_ids: list[int],
    times_s: np.ndarray,
    threshold: float = 5.0,
) -> pd.DataFrame:
    """
    Time points where activity across channels is far from typical.

    Each channel is scaled by its median and MAD. The score is the root mean
    square over channels, itself compared with its own median and MAD, so
    ``threshold`` counts robust standard deviations. A flagged period is
    unusual for this recording. It may be a burst, an artifact or a change in
    state, and the method cannot tell which.
    """
    data = as_matrix(activity)
    if len(data) < 10:
        raise ValueError("At least 10 time points are needed.")
    if threshold <= 0:
        raise ValueError("The threshold must be positive.")
    centre = np.median(data, axis=0)
    spread = MAD_TO_SD * np.median(np.abs(data - centre), axis=0)
    # Mostly silent channels have a MAD of 0. Their SD is used instead.
    spread = np.where(spread > 0, spread, data.std(axis=0))
    used = spread > 0
    columns = ["time_s", "score", "strongest_channel"]
    if not used.any():
        return pd.DataFrame(columns=columns)

    scaled = (data[:, used] - centre[used]) / spread[used]
    size = np.sqrt(np.mean(scaled ** 2, axis=1))
    middle = np.median(size)
    width = MAD_TO_SD * np.median(np.abs(size - middle))
    if width == 0:
        width = size.std()
    if width == 0:
        return pd.DataFrame(columns=columns)
    score = (size - middle) / width
    found = np.flatnonzero(score >= threshold)
    names = np.asarray(channel_ids)[used]
    return pd.DataFrame({
        "time_s": np.asarray(times_s)[found],
        "score": score[found],
        "strongest_channel": names[np.abs(scaled[found]).argmax(axis=1)],
    }, columns=columns)
