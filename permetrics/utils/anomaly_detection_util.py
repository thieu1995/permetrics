"""Array validation and point, event and range calculations for anomaly detection."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import distance_transform_edt, minimum_filter1d

from permetrics.utils.multilabel_util import safe_ratio, score_counts


def _numeric(data, name):
    values = np.asarray(data)
    if not values.size or values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real values.")
    return values


def format_anomaly_data(y_true, y_pred):
    """Align independent series by column and retain the original score precision."""
    target = _numeric(y_true, "y_true")
    scores = _numeric(y_pred, "y_pred")
    if target.ndim == 1:
        target = target[:, None]
    if scores.ndim == 1:
        scores = scores[:, None]
    if target.ndim != 2 or scores.shape != target.shape:
        raise ValueError("y_true and y_pred must have matching shapes (n_samples,) or (n_samples, n_series).")
    if not np.all((target == 0) | (target == 1)):
        raise ValueError("y_true must use 0 for normal and 1 for anomalous observations.")
    return target.astype(bool, copy=False), scores


def decisions(scores, threshold, higher_is_anomaly):
    """Apply inclusive cutoffs without transforming or negating the input scores."""
    values = _numeric(threshold, "threshold")
    if values.ndim and values.shape != (scores.shape[1],):
        raise ValueError("threshold must be a scalar or one value per series.")
    return scores >= values if higher_is_anomaly else scores <= values


def reduce_series(values, multi_output):
    """Return one value per series or a normalized average over columns."""
    values = np.asarray(values, dtype=float)
    if isinstance(multi_output, str):
        if multi_output == "raw_values":
            return float(values[0]) if len(values) == 1 else values
        if multi_output == "uniform_average":
            return float(values.mean())
        raise ValueError("multi_output must be 'raw_values', 'uniform_average' or relative series weights.")
    weights = _numeric(multi_output, "multi_output")
    if weights.shape != values.shape or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("Provide one non-negative weight per series with positive total weight.")
    keep = weights > 0
    return float(np.average(values[keep], weights=weights[keep] / weights.max()))


def _number(value, name, low, high):
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not low <= value <= high):
        raise ValueError(f"{name} must be a finite number in [{low}, {high}].")
    return float(value)


def _size(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return int(value)


def point_score(target, predicted, metric, fallback, beta=1):
    """Evaluate one binary decision vector using the library's contingency scores."""
    tp = np.count_nonzero(target & predicted)
    fp = np.count_nonzero(predicted) - tp
    fn = np.count_nonzero(target) - tp
    tn = len(target) - tp - fp - fn
    if metric == "AS":
        return (tp + tn) / len(target)
    if metric == "FPR":
        return fp / (fp + tn) if fp + tn else fallback
    if metric == "FNR":
        return fn / (tp + fn) if tp + fn else fallback
    return score_counts(metric, (tp, fp, fn, tn), fallback, beta)


def score_groups(scores, higher_is_anomaly):
    """Map each score to a dense rank starting at zero for the most anomalous group."""
    levels, ranks = np.unique(scores, return_inverse=True)
    if higher_is_anomaly:
        return levels[::-1], len(levels) - 1 - ranks
    return levels, ranks


def _roc_area(tpr, fpr, limit):
    if limit == 1:
        return trapezoid(tpr, fpr)
    # Interpolate at the FPR budget, then apply McClish's standardization.
    stop = np.searchsorted(fpr, limit, side="right")
    height = np.interp(limit, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1])
    area = trapezoid(np.r_[tpr[:stop], height], np.r_[fpr[:stop], limit])
    chance = 0.5 * limit ** 2
    return 0.5 * (1 + (area - chance) / (limit - chance))


def curve_score(target, scores, metric, higher_is_anomaly, fallback, max_fpr=1):
    """Evaluate every distinct threshold as a group, including ties at the cutoff."""
    limit = _number(max_fpr, "max_fpr", 0, 1)
    if limit == 0:
        raise ValueError("max_fpr must be positive.")
    levels, ranks = score_groups(scores, higher_is_anomaly)
    tp = np.cumsum(np.bincount(ranks, weights=target))
    alerts = np.cumsum(np.bincount(ranks))
    if metric in ("BF1", "threshold"):
        f1 = 2 * tp / (alerts + tp[-1])
        best = np.argmax(f1)
        return levels[best] if metric == "threshold" else f1[best]
    if tp[-1] == 0:
        return fallback
    recall = np.r_[0, tp / tp[-1]]
    precision = tp / alerts
    if metric == "APS":
        return np.dot(np.diff(recall), precision)
    if metric == "PRAUC":
        return trapezoid(np.r_[1, precision], recall)
    if tp[-1] == len(target):
        return fallback
    fpr = np.r_[0, (alerts - tp) / (len(target) - tp[-1])]
    return _roc_area(recall, fpr, limit)


def budget_score(target, scores, metric, higher_is_anomaly, fallback, k):
    """Evaluate a fixed alert budget, retaining input order within equal scores."""
    positives = np.count_nonzero(target)
    k = positives if k is None else _size(k, "k", 1)
    if k > len(target):
        raise ValueError("k cannot exceed the number of observations.")
    if not k:
        return fallback
    _, ranks = score_groups(scores, higher_is_anomaly)
    hits = np.count_nonzero(target[np.argsort(ranks, kind="stable")[:k]])
    if metric == "PAK":
        return hits / k
    if metric == "RAK":
        return hits / positives if positives else fallback
    if metric == "F1K":
        return 2 * hits / (k + positives)
    return hits * len(target) / (k * positives) if positives else fallback


def event_bounds(mask):
    """Return sorted starts and exclusive ends for maximal contiguous positive runs."""
    changes = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return changes[::2], changes[1::2]


def _hits(mask, starts, ends):
    prefix = np.r_[0, np.cumsum(mask)]
    return prefix[ends] - prefix[starts]


def _harmonic(precision, recall, beta=1):
    beta = _number(beta, "beta", 0, np.inf)
    a, b = (1, beta ** 2) if beta <= 1 else ((1 / beta) ** 2, 1)
    denominator = b * precision + a * recall
    if beta == 0:
        return precision
    return (a + b) * precision * recall / denominator if denominator else 0.0


def _event_fraction(events, other, fallback):
    starts, ends = event_bounds(events)
    return np.mean(_hits(other, starts, ends) > 0) if starts.size else fallback


def event_score(target, predicted, metric, fallback):
    """Count events with at least one overlap, without one-to-one assignment."""
    if metric == "MTTD":
        starts, ends = event_bounds(target)
        alarms = np.r_[np.flatnonzero(predicted), len(target)]
        first = alarms[np.searchsorted(alarms, starts)]
        detected = first < ends
        return (first - starts)[detected].mean() if detected.any() else np.inf
    if metric == "EP":
        return _event_fraction(predicted, target, fallback)
    recall = _event_fraction(target, predicted, fallback)
    if metric == "ER":
        return recall
    if metric == "CF1":
        precision = point_score(target, predicted, "PS", fallback)
    else:
        precision = _event_fraction(predicted, target, fallback)
    return _harmonic(precision, recall)


def range_overlap(reference, other, fallback, alpha, bias, cardinality):
    """Mean Tatbul range reward using disjoint runs and weighted positions within each run."""
    alpha = _number(alpha, "alpha", 0, 1)
    if bias not in ("flat", "front", "middle", "back"):
        raise ValueError("bias must be 'flat', 'front', 'middle' or 'back'.")
    if cardinality not in ("one", "reciprocal"):
        raise ValueError("cardinality must be 'one' or 'reciprocal'.")
    starts, ends = event_bounds(reference)
    if not starts.size:
        return fallback
    # Number of intersecting runs, without constructing a matrix of range pairs.
    left, right = event_bounds(other)
    count = np.searchsorted(left, ends) - np.searchsorted(right, starts, side="right")
    lengths = ends - starts
    if bias == "flat":
        fraction = _hits(other, starts, ends) / lengths
    else:
        indices = np.flatnonzero(reference)
        forward = indices - np.repeat(starts, lengths) + 1
        backward = np.repeat(ends, lengths) - indices
        weight = {"front": backward, "middle": np.minimum(forward, backward), "back": forward}[bias]
        offsets = np.cumsum(lengths) - lengths
        fraction = np.add.reduceat(weight * other[indices], offsets) / np.add.reduceat(weight, offsets)
    if cardinality == "reciprocal":
        fraction /= np.maximum(count, 1)
    return np.mean(alpha * (count > 0) + (1 - alpha) * fraction)


def range_fscore(target, predicted, fallback, beta, alpha, bias, cardinality, precision_alpha, precision_bias):
    """Combine the two directional range rewards with independent existence and position options."""
    recall = range_overlap(target, predicted, fallback, alpha, bias, cardinality)
    precision = range_overlap(predicted, target, fallback, precision_alpha, precision_bias, cardinality)
    return _harmonic(precision, recall, beta)


def adjusted_score(target, predicted, metric, fallback, k=0):
    """Point adjustment with a strict percentage cutoff, or exact normalized area over all cutoffs."""
    k = _number(k, "k", 0, 100)
    starts, ends = event_bounds(target)
    lengths = ends - starts
    hits = _hits(predicted, starts, ends)
    positives = np.count_nonzero(target)
    fp = np.count_nonzero(predicted) - hits.sum()
    if metric == "AUPAF1":
        # At each breakpoint, the affected range loses its bonus for all higher cutoffs.
        order = np.argsort(hits / lengths)
        boundaries = np.r_[0, (hits / lengths)[order], 1]
        tp = positives - np.r_[0, np.cumsum((lengths - hits)[order])]
        f1 = safe_ratio(2 * tp, positives + tp + fp, fallback)
        return np.dot(np.diff(boundaries), f1)
    tp = np.where(100 * hits > k * lengths, lengths, hits).sum()
    name = {"PAP": "PS", "PAR": "RS", "PAF1": "FBS"}[metric]
    return score_counts(name, (tp, fp, positives - tp, len(target) - positives - fp), fallback, 1)


def _buffer_areas(target, ranks, counts, starts, ends, distance, radius):
    # Overlapping shoulders take their maximum. Each original event keeps its identity.
    if radius:
        labels = np.where(distance <= radius, 1 - (1 - 1 / np.sqrt(2)) * (distance / radius), 0)
        best = minimum_filter1d(ranks, size=2 * min(radius, len(target)) + 1, mode="nearest")
    else:
        labels = target
        best = ranks
    # The best rank in each extended interval determines the first threshold that hits it.
    boundaries = np.column_stack((starts, ends)).ravel()
    if boundaries[-1] == len(target):
        boundaries = boundaries[:-1]
    first = np.minimum.reduceat(best, boundaries)[::2]
    existence = np.cumsum(np.bincount(first, minlength=len(counts))) / len(starts)
    positive_mass = (target.sum() + labels.sum()) / 2
    tp = np.cumsum(np.bincount(ranks, weights=labels))
    fp = np.cumsum(np.bincount(ranks, weights=1.0 - labels))
    recall = np.minimum(tp / positive_mass, 1) * existence
    fpr = np.minimum(fp / (len(target) - positive_mass), 1)
    roc = trapezoid(np.r_[0, recall, 1], np.r_[0, fpr, 1])
    pr = trapezoid(np.r_[1, tp / counts], np.r_[0, recall])
    return roc, pr


def buffered_score(target, scores, metric, higher_is_anomaly, fallback, size):
    """Range AUC or volume over buffer widths, integrating all distinct score thresholds."""
    volume = metric in ("VUSROC", "VUSPR")
    if size is not None:
        size = _size(size, "max_buffer_size" if volume else "buffer_size")
    if not target.any():
        return fallback
    if target.all():
        return fallback if metric in ("RAUCROC", "VUSROC") else 1.0
    starts, ends = event_bounds(target)
    if size is None:
        size = int(np.median(ends - starts)) * (2 if volume else 1)
    _, ranks = score_groups(scores, higher_is_anomaly)
    counts = np.cumsum(np.bincount(ranks))
    distance = distance_transform_edt(~target)
    index = 0 if metric in ("RAUCROC", "VUSROC") else 1

    def area(radius):
        return _buffer_areas(target, ranks, counts, starts, ends, distance, radius)[index]

    if not volume:
        return area(size // 2)
    # Widths 2r and 2r+1 have identical half-widths. Count both without recomputing.
    total = sum(2 * area(r) for r in range((size + 1) // 2))
    if size % 2 == 0:
        total += area(size // 2)
    return total / (size + 1)
