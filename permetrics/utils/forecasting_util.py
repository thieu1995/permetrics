"""Shape checks and loss calculations for time series forecasts."""

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import ndtr


def real_array(data, name):
    """Reject missing, non-numeric and non-finite inputs before any arithmetic."""
    values = np.asarray(data)
    if not values.size or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numbers.")
    return values.astype(float, copy=False)


def series(data, name, shape=None):
    """Represent univariate and panel data as (time, series), including one-step horizons."""
    values = real_array(data, name)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or (shape is not None and values.shape != shape):
        raise ValueError(f"{name} must have shape {shape or '(time,) or (time, series)'}.")
    return values


def forecasts(data, name, shape):
    """Add a singleton series axis for a univariate quantile or ensemble matrix."""
    values = real_array(data, name)
    if values.ndim == 2:
        values = values[:, None, :]
    if values.ndim != 3 or values.shape[:2] != shape:
        raise ValueError(f"{name} must match y_true with an extra final axis for quantiles or ensemble members.")
    return values


def weights(data, name, size):
    """Validate relative weights and rescale to avoid overflow in their sum."""
    if data is None:
        return None
    values = real_array(data, name)
    if values.shape != (size,) or np.any(values < 0) or not np.any(values > 0):
        raise ValueError(f"{name} must contain {size} non-negative weights with a positive sum.")
    return values / values.max()


def average(values, weight):
    """Average over the first axis, excluding zero-weight entries even when undefined."""
    if weight is None:
        return np.mean(values, axis=0)
    active = weight > 0
    return np.average(values[active], weights=weight[active], axis=0)


def history(y_train, n_series):
    """Check that the observations preceding the forecast have the same columns."""
    train = series(y_train, "y_train")
    if train.shape[1] != n_series:
        raise ValueError("y_train must have the same number of series as y_true.")
    return train


def seasonal_scale(y_train, n_series, m, squared=False, trim_leading_zeros=False):
    """Mean absolute or squared lag-m difference, estimated on history only."""
    train = history(y_train, n_series)
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or not 1 <= m < len(train):
        raise ValueError("m must be a positive integer smaller than the length of y_train.")
    m = int(m)
    if not isinstance(trim_leading_zeros, (bool, np.bool_)):
        raise ValueError("trim_leading_zeros must be boolean.")
    delta = train[m:] - train[:-m]
    errors = delta ** 2 if squared else np.abs(delta)
    if trim_leading_zeros:
        # Count a pair only when its earlier observation is at or after the first sale.
        active = np.maximum.accumulate(train[:-m] != 0, axis=0)
        counts = active.sum(axis=0)
        if np.any(counts == 0):
            raise ValueError("Each series needs more than m observations from its first nonzero value.")
        return np.sum(errors, axis=0, where=active) / counts
    return errors.mean(axis=0)


def smape(target, prediction, weight):
    """M4 percentage scale, assigning zero error to a pair of zeros."""
    scale = np.abs(target) + np.abs(prediction)
    ratios = np.divide(np.abs(target - prediction), scale, where=scale > 0, out=np.zeros_like(scale))
    return 200 * average(ratios, weight)


def quantile_grid(y_pred, quantiles, shape):
    """Check that each increasing level corresponds to one ordered forecast."""
    predictions = forecasts(y_pred, "y_pred", shape)
    levels = real_array(quantiles, "quantiles")
    if (levels.shape != (predictions.shape[-1],) or np.any(np.diff(levels) <= 0)
            or np.any((levels <= 0) | (levels >= 1))):
        raise ValueError("quantiles must give one strictly increasing level in (0, 1) per forecast.")
    if np.any(np.diff(predictions, axis=-1) < 0):
        raise ValueError("Quantile forecasts must be non-decreasing along the last axis.")
    return predictions, levels


def pinball(target, prediction, alpha):
    """Asymmetric absolute loss, broadcast over quantile levels."""
    error = target - prediction
    return np.where(error >= 0, alpha * error, (alpha - 1) * error)


def tail_probability(alpha):
    """Validate the total probability outside a central interval."""
    if not isinstance(alpha, (int, float, np.integer, np.floating)) or not 0 < alpha < 1:
        raise ValueError("alpha must be the total tail probability in (0, 1).")
    return float(alpha)


def interval_score(target, lower, upper, alpha):
    """Central interval width plus the penalties for missing either bound."""
    alpha = tail_probability(alpha)
    miss = np.maximum(lower - target, 0) + np.maximum(target - upper, 0)
    return upper - lower + 2 * miss / alpha


def ensemble_crps(target, members, fair):
    """Compute CRPS from adjacent order statistics in O(M log M) time per forecast."""
    size = members.shape[-1]
    if not isinstance(fair, (bool, np.bool_)) or (fair and size < 2):
        raise ValueError("fair must be boolean and fair=True needs at least two members.")
    # Combine the absolute and pairwise terms per order statistic. Each
    # prediction below the target has i smaller members; above it the ranks
    # reverse. All contributions are nonnegative, even in the fair score.
    residual = np.sort(members, axis=-1) - target[..., None]
    ranks = np.arange(size, dtype=float)
    weights = (2 * ranks + 1 - int(fair)) / (size * (size - int(fair)))
    return np.maximum(residual, 0) @ weights[::-1] - np.minimum(residual, 0) @ weights


def normal_crps(target, mean, sigma):
    """Closed-form Gaussian CRPS, using absolute error for a point mass."""
    error = target - mean
    z = np.divide(error, sigma, out=np.zeros_like(error), where=sigma > 0)
    density = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    score = error * (2 * ndtr(z) - 1) + sigma * (2 * density - 1 / np.sqrt(np.pi))
    return np.where(sigma > 0, score, np.abs(error))


def energy_score(target, members):
    """Euclidean energy score of one multivariate ensemble (series by members)."""
    distance = np.linalg.norm(members - target[:, None], axis=0)
    return distance.mean() - pdist(members.T).sum() / members.shape[1] ** 2


def variogram_score(target, members, p):
    """Variogram score of one ensemble, counting both orders of each pair."""
    observed = pdist(target[:, None]) ** p
    expected = sum(pdist(member[:, None]) ** p for member in members.T) / members.shape[1]
    return 2 * np.sum((observed - expected) ** 2)
