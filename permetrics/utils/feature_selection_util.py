"""Feature membership masks and pairwise selection stability."""

import numpy as np

from permetrics.utils.multilabel_util import safe_ratio


def selections(data, name):
    """Use one binary row per selection and one column per candidate feature."""
    values = np.asarray(data)
    if (values.ndim not in (1, 2) or not values.size or values.dtype.kind not in "biuf"
            or not np.all((values == 0) | (values == 1))):
        raise ValueError(f"{name} must be a nonempty binary vector or matrix.")
    return np.atleast_2d(values.astype(bool, copy=False))


def encode_subsets(subsets, features, relevant):
    """Encode feature IDs against an explicit universe, including never-selected IDs."""
    if isinstance(features, (str, bytes, set, frozenset)):
        raise ValueError("features must specify the column order.")
    names = list(features)
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide a nonempty universe of distinct features.")
    locations = {v: i for i, v in enumerate(names)}

    def encode(subset):
        if isinstance(subset, (str, bytes)):
            raise ValueError("Each subset must be a collection of feature IDs.")
        mask = np.zeros(len(names), dtype=bool)
        for feature in subset:
            if feature not in locations or mask[locations[feature]]:
                raise ValueError(f"Unknown or repeated feature ID: {feature!r}.")
            mask[locations[feature]] = True
        return mask

    rows = [encode(subset) for subset in subsets]
    if not rows:
        raise ValueError("Provide at least one subset.")
    return None if relevant is None else encode(relevant), np.stack(rows), names


def stability(rows, metric):
    """Compute global or pairwise stability without building a runs-by-runs-by-features tensor."""
    m, d = rows.shape
    if m < 2:
        raise ValueError("Stability requires at least two selection runs.")
    sizes = rows.sum(axis=1, dtype=float)
    if metric == "KI" and np.any(sizes != sizes[0]):
        raise ValueError("Kuncheva's index requires equal subset sizes.")
    if metric == "NS":
        frequency = rows.mean(axis=0)
        rate = frequency.mean()
        if rate in (0, 1):
            return 1.0
        variance = (frequency * (1 - frequency)).mean() * m / (m - 1)
        return float(1 - variance / (rate * (1 - rate)))
    # Accumulate one block of pairs per run. Indicator products count common features.
    masks = rows.astype(float)
    total = 0.0
    for i, a in enumerate(sizes[:-1]):
        b = sizes[i + 1:]
        common = masks[i + 1:] @ masks[i]
        total += _similarity(metric, d, a, b, common).sum()
    return float(total / (m * (m - 1) / 2))


def _similarity(metric, d, a, b, common):
    if metric == "JS":
        return safe_ratio(common, a + b - common, 1)
    if metric == "DS":
        return safe_ratio(2 * common, a + b, 1)
    if metric == "OS":
        return np.where((a + b) == 0, 1, safe_ratio(common, np.sqrt(a * b), 0))
    if metric == "HS":
        return 1 - (a + b - 2 * common) / d
    if metric == "KI":
        if a == 0 or a == d:
            return np.ones_like(b)
        return (d * common - a ** 2) / (a * (d - a))
    if metric == "LS":
        scale = np.minimum(a, b) - np.maximum(0, a + b - d)
        values = safe_ratio(common - a * b / d, scale, 0)
    else:
        scale = np.sqrt(a * (d - a) * b * (d - b))
        values = safe_ratio(d * common - a * b, scale, 0)
    return np.where((scale == 0) & (a == b), 1, values)
