"""Inputs and catalog diagnostics for recommendation lists."""

from collections import Counter
from collections.abc import Mapping
from itertools import combinations

import numpy as np
from scipy.spatial.distance import pdist


def _items(row, name, ordered=True):
    if (not isinstance(row, (list, tuple, np.ndarray, set, frozenset))
            or (ordered and isinstance(row, (set, frozenset))) or (isinstance(row, np.ndarray) and row.ndim != 1)):
        raise ValueError(f"{name} must contain item lists in the required order.")
    items = list(row)
    if any(not isinstance(i, (str, int, np.integer)) or isinstance(i, bool) for i in items):
        raise ValueError("Item IDs must be strings or integers.")
    if len(set(items)) != len(items):
        raise ValueError(f"Duplicate items in {name}.")
    return items


def rows(data, name, ordered=True):
    """Distinguish a single list from a panel of independent user lists."""
    if (isinstance(data, (tuple, list, np.ndarray)) and not (isinstance(data, np.ndarray) and data.ndim == 0)
            and len(data) and isinstance(data[0], (list, tuple, np.ndarray, set, frozenset))):
        return [_items(row, name, ordered) for row in data]
    return [_items(data, name, ordered)]


def aligned(data, name, count, ordered=False):
    """Validate one collection per user."""
    result = rows(data, name, ordered=ordered)
    if len(result) != count:
        raise ValueError(f"{name} must have one row per user.")
    return result


def exposure(lists, catalog):
    """Return frequencies across an explicit catalog, including items never shown."""
    counts = Counter(item for row in lists for item in row)
    universe = _items(catalog, "catalog", ordered=False)
    if not universe or counts.keys() - set(universe):
        raise ValueError("catalog must be nonempty and contain all recommended items.")
    return np.array([counts[item] for item in universe], dtype=float)


def popularity_scores(lists, popularity, novelty):
    """Compute per-user average training frequency or self-information."""
    if not isinstance(popularity, Mapping) or not popularity:
        raise ValueError("Provide popularity as an item-to-count mapping.")
    counts = np.asarray(list(popularity.values()))
    if counts.dtype.kind not in "iuf" or not np.isfinite(counts).all() or np.any(counts < 0) or not counts.any():
        raise ValueError("Historical counts must be nonnegative and have positive total.")
    if any(i not in popularity for row in lists for i in row):
        raise ValueError("Missing popularity for a recommended item.")
    values = counts.astype(float)
    if novelty:
        with np.errstate(divide="ignore"):
            values = np.log2(values.sum()) - np.log2(values)
    lookup = dict(zip(popularity, values))
    return [np.mean([lookup[i] for i in row]) if row else 0.0 for row in lists]


def diversity(row, features):
    """Return the average distance among unordered item pairs."""
    if not isinstance(features, Mapping) or any(i not in features for i in row):
        raise ValueError("Supply item_features for all recommended items.")
    if not row:
        return 0.0
    data = np.asarray([features[i] for i in row])
    if data.ndim != 2 or data.dtype.kind not in "biuf" or not np.isfinite(data).all() or not data.any(axis=1).all():
        raise ValueError("Item features must be aligned, finite, nonzero vectors.")
    return float(pdist(data.astype(float), "cosine").mean()) if len(row) > 1 else 0.0


def personalization(lists):
    """Average inter-user Jaccard distance without materializing a user similarity matrix."""
    if len(lists) < 2:
        raise ValueError("Personalization requires at least two users.")
    total = 0.0
    for a, b in combinations(map(set, lists), 2):
        union = a | b
        if union:
            total += 1 - len(a & b) / len(union)
    return 2 * total / (len(lists) * (len(lists) - 1))
