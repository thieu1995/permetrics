"""Right-censored observations, Kaplan-Meier weights and risk comparisons."""

import numpy as np
from scipy.integrate import trapezoid


def vector(values, name):
    """Check a nonempty finite vector."""
    data = np.asarray(values)
    if data.ndim != 1 or not data.size or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a nonempty finite numeric vector.")
    return data.astype(float)


def observations(y_true, event_observed):
    """Check nonnegative follow-up times and binary event indicators."""
    time = vector(y_true, "Follow-up time")
    event = np.ones(time.shape, dtype=bool) if event_observed is None else np.asarray(event_observed)
    if np.any(time < 0) or event.shape != time.shape or event.dtype.kind not in "biuf" or not np.isin(event, [0, 1]).all():
        raise ValueError("Provide nonnegative times and one binary event indicator per time.")
    return time, event.astype(bool)


def horizons(times):
    """Validate a scalar horizon or strictly increasing grid."""
    grid = vector(np.atleast_1d(times), "times")
    if grid[0] < 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("times must be nonnegative and strictly increasing.")
    return grid


def kaplan_meier(time, event, reverse=False):
    """Estimate a right-continuous step function, removing events first for censoring ties."""
    grid, indices, counts = np.unique(time, return_inverse=True, return_counts=True)
    observed = np.bincount(indices.ravel(), weights=event)
    at_risk = np.cumsum(counts[::-1])[::-1]
    if reverse:
        at_risk, observed = at_risk - observed, counts - observed
    hazard = np.divide(observed, at_risk, out=np.zeros_like(observed), where=at_risk > 0)
    return grid, np.r_[1.0, np.cumprod(1 - hazard)]


def inverse_weights(curve, times):
    """Reject horizons outside the identifiable censoring distribution."""
    grid, survival = curve
    probs = survival[np.searchsorted(grid, times, side="right")]
    if np.any(probs <= 0) or (survival[-1] < 1 and np.any(times > grid[-1])):
        raise ValueError("Censoring survival must be positive and estimable at the requested times.")
    return 1.0 / probs


def concordance(time, event, risk, weights, tied_tol):
    """Count lower and tied risks in the growing risk set using a Fenwick tree."""
    if not np.isfinite(tied_tol) or tied_tol < 0:
        raise ValueError("tied_tol must be finite and nonnegative.")
    levels, ranks = np.unique(risk, return_inverse=True)
    tree = np.zeros(levels.size + 1, dtype=int)

    def prefix(stop):
        count = 0
        while stop:
            count += tree[stop]
            stop -= stop & -stop
        return count

    def insert(rows):
        for i in rows:
            j = ranks[i] + 1
            while j < tree.size:
                tree[j] += 1
                j += j & -j

    # At equal times insert censored subjects first. Evaluate all events before inserting any.
    order = np.argsort(-time, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(time[order])) + 1, len(time)]
    numerator = denominator = 0.0
    for start, stop in zip(starts[:-1], starts[1:]):
        block = order[start:stop]
        events = block[event[block]]
        insert(block[~event[block]])
        for i in events:
            low = prefix(np.searchsorted(levels, risk[i] - tied_tol))
            high = prefix(np.searchsorted(levels, risk[i] + tied_tol, side="right"))
            numerator += weights[i] * (low + high) / 2
            denominator += weights[i] * (stop - len(events))
        insert(events)
    if denominator == 0:
        raise ValueError("At least one comparable pair is required.")
    return float(numerator / denominator)


def auc(time, event, risk, horizon, curve, tied_tol):
    """Compare cases against sorted controls without a pairwise matrix."""
    cases = event & (time <= horizon)
    controls = np.sort(risk[time > horizon])
    if not cases.any() or not controls.size:
        raise ValueError("Every AUC horizon requires both cases and controls.")
    weights = inverse_weights(curve, time[cases])
    lower = np.searchsorted(controls, risk[cases] - tied_tol)
    upper = np.searchsorted(controls, risk[cases] + tied_tol, side="right")
    return np.average((lower + upper) / (2 * controls.size), weights=weights)


def probability_loss(time, event, probabilities, horizon, curve, log):
    """Weight observed cases and controls by inverse censoring survival."""
    cases, controls = event & (time <= horizon), time > horizon
    a = inverse_weights(curve, time[cases])
    b = inverse_weights(curve, horizon)
    errors = np.where(controls, 1 - probabilities, probabilities)
    losses = -np.log(np.maximum(1 - errors, np.finfo(float).eps)) if log else errors ** 2
    return (np.dot(a, losses[cases]) + b * losses[controls].sum()) / len(time)


def summarize(scores, grid, integrate):
    """Return one value per horizon or a time-normalized trapezoid integral."""
    if integrate:
        if len(grid) < 2:
            raise ValueError("Integration requires at least two horizons.")
        return float(trapezoid(scores, grid) / (grid[-1] - grid[0]))
    return float(scores[0]) if len(grid) == 1 else np.asarray(scores)
