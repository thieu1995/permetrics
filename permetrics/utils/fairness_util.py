"""Binary decisions and weighted group-level rates."""

import numpy as np

from permetrics.utils.multilabel_util import safe_ratio


def decisions(y_true, y_pred, threshold, sample_weight):
    """Check binary labels, positive probabilities and optional observation weights."""
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    if pred.ndim != 1 or not pred.size or pred.dtype.kind not in "biuf" or not np.all((0 <= pred) & (pred <= 1)):
        raise ValueError("y_pred must be a nonempty vector of binary labels or probabilities.")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1].")
    if y_true is not None and (truth.shape != pred.shape or truth.dtype.kind not in "biuf" or not np.isin(truth, [0, 1]).all()):
        raise ValueError("Supply one binary label per prediction.")
    weights = np.ones(len(pred)) if sample_weight is None else np.asarray(sample_weight)
    if weights.shape != pred.shape or weights.dtype.kind not in "iuf" or not np.isfinite(weights).all() or np.any(weights < 0) or not weights.any():
        raise ValueError("Provide nonnegative finite sample weights with a positive sum.")
    return None if y_true is None else truth.astype(bool), pred >= threshold, weights.astype(float)


def group_indices(groups, n):
    """Factorize group labels or intersectional rows in first-seen order."""
    values = np.asarray(groups, dtype=object)
    if values.ndim not in (1, 2) or not values.size or len(values) != n:
        raise ValueError("Provide one sensitive_features row per prediction.")
    for value in values.flat:
        if not isinstance(value, (str, int, float, np.integer, np.floating, np.bool_)) or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            raise ValueError("Use finite numeric or string group labels.")
    keys = {}
    codes = [keys.setdefault(tuple(row) if values.ndim == 2 else row, len(keys)) for row in values]
    if len(keys) < 2:
        raise ValueError("Provide at least two distinct groups.")
    return list(keys), np.asarray(codes)


def rates(truth, pred, weights, groups, zero_division):
    """Return labels and aligned vectors of rates for active groups."""
    if zero_division not in (0, 1) and not np.isnan(zero_division):
        raise ValueError("zero_division must be 0, 1 or NaN.")
    names, codes = group_indices(groups, len(pred))

    def count(mask):
        return np.bincount(codes, weights=weights * mask)

    total = count(True)
    if np.any(total == 0):
        raise ValueError("Each group must have positive total weight.")
    selected = count(pred)
    data = {"weight": total, "SR": selected / total}
    if truth is not None:
        tp, fp, tn = count(truth & pred), count(~truth & pred), count(~truth & ~pred)
        data.update(TPR=safe_ratio(tp, count(truth), zero_division), FPR=safe_ratio(fp, count(~truth), zero_division),
                    PPV=safe_ratio(tp, selected, zero_division), NPV=safe_ratio(tn, count(~pred), zero_division),
                    ACC=(tp + tn) / total, ERR=count(truth != pred) / total)
    return names, data


def disparity(rates, ratio):
    """Compare the minimum and maximum rates, propagating undefined rates."""
    maximum, minimum = np.max(rates), np.min(rates)
    if ratio:
        return float(minimum / maximum) if maximum else 1.0
    return float(maximum - minimum)
