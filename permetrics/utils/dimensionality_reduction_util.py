"""Pairwise distances and nearest-neighbor ranks for embedding diagnostics."""

import numpy as np
from scipy.spatial.distance import pdist, squareform


def distances(data, metric, name):
    """Return condensed distances, validating precomputed square matrices."""
    x = np.asarray(data)
    if x.ndim != 2 or not x.size or len(x) < 2 or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite 2D array with at least two rows.")
    if metric == "precomputed":
        if x.shape[0] != x.shape[1] or np.any(x < 0) or np.any(x.diagonal()) or not np.allclose(x, x.T):
            raise ValueError(f"{name} must be a symmetric nonnegative distance matrix with zero diagonal.")
        return squareform(x.astype(float), checks=False)
    values = pdist(x.astype(float), metric=metric)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"The distance metric produced invalid distances for {name}.")
    return values


def ranks(distances):
    """Compute one-based neighbor ranks. A sample is never its own neighbor."""
    matrix = squareform(distances)
    np.fill_diagonal(matrix, np.inf)
    order = np.argsort(matrix, axis=1, kind="stable")
    result = np.empty_like(order)
    np.put_along_axis(result, order, np.arange(1, len(order) + 1)[None, :], axis=1)
    return result


def neighborhood_score(original, embedded, k, metric):
    """Compare local neighborhoods using the two rank matrices."""
    n = len(original)
    if metric == "AUC_RNX":
        if n < 3:
            raise ValueError("AUC_RNX requires at least three observations.")
        # Each pair first belongs to both neighborhoods at the larger of its two ranks.
        first = np.maximum(original, embedded)
        sizes = np.arange(1, n - 1)
        common = np.cumsum(np.bincount(first.ravel()))[sizes]
        q = common / (n * sizes)
        return float(np.average(((n - 1) * q - sizes) / (n - 1 - sizes), weights=1 / sizes))
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k < n:
        raise ValueError("k must be a positive integer smaller than n_samples.")
    k = int(k)
    if metric in ("TW", "CT"):
        if 2 * k >= n:
            raise ValueError("Trustworthiness and continuity require k < n_samples / 2.")
        if metric == "CT":
            original, embedded = embedded, original
        penalty = np.maximum(original[embedded <= k] - k, 0).sum()
        return float(1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1)))
    common = np.count_nonzero((original <= k) & (embedded <= k), axis=1)
    if metric == "NJS":
        return float(np.mean(common / (2 * k - common)))
    q = float(common.mean() / k)
    if metric == "QNX":
        return q
    if metric == "LCMC":
        return q - k / (n - 1)
    if k == n - 1:
        raise ValueError("RNX requires k < n_samples - 1.")
    return ((n - 1) * q - k) / (n - 1 - k)
