"""Rollout, benchmark and logged-action calculations for reinforcement learning."""

import numpy as np
from scipy.special import logsumexp

from permetrics.utils.data_util import check_number


def episodes(values, name):
    """Return one vector per episode without padding ragged trajectories."""
    if not isinstance(values, (tuple, list, np.ndarray)) or (isinstance(values, np.ndarray) and values.ndim == 0) or not len(values):
        raise ValueError(f"{name} must be a nonempty vector or collection of episodes.")
    if np.isscalar(values[0]):
        values = [values]
    rows = []
    for row in values:
        data = np.asarray(row)
        if data.ndim != 1 or not data.size or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
            raise ValueError(f"Each {name} row must be a nonempty vector of finite real numbers.")
        rows.append(data.astype(float, copy=False))
    return rows


def unit_interval(value, name):
    """Check a scalar discount, probability or quantile level."""
    value = check_number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1].")
    return value


def returns(rows, gamma):
    """Compute one return per episode with discount exponent starting at zero."""
    gamma = unit_interval(gamma, "gamma")
    if gamma == 1:
        return np.array([row.sum() for row in rows])
    return np.array([np.dot(row, gamma ** np.arange(len(row))) for row in rows])


def lower_tail(values, alpha):
    """Average exactly the lowest alpha mass of an empirical distribution."""
    alpha = unit_interval(alpha, "alpha")
    if alpha == 0:
        raise ValueError("alpha must be strictly positive.")
    ordered = np.sort(values)
    mass = len(values) * alpha
    count = int(mass)
    if count == 0:
        return float(ordered[0])
    total = ordered[:count].sum()
    if count < len(ordered):
        total += (mass - count) * ordered[count]
    return float(total / mass)


def score_matrix(scores, name):
    """Require one column per task and at least one evaluation run."""
    data = np.asarray(scores)
    if data.ndim not in (1, 2) or not data.size or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a finite vector or run-by-task matrix.")
    return data[:, None] if data.ndim == 1 else data


def improvement_probability(scores, baseline):
    """Compare independent runs within each task, with half credit for ties."""
    other = score_matrix(baseline, "baseline")
    if scores.shape[1] != other.shape[1]:
        raise ValueError("The score and baseline matrices must cover the same tasks.")
    # Mixed integer types can promote to float64, merging adjacent ranks.
    # Negative signed values always lose against every unsigned value, so
    # count these pairs first and compare the nonnegative values as uint64.
    mixed = scores.dtype.kind in "iu" and other.dtype.kind in "iu" and np.result_type(scores, other).kind == "f"
    results = []
    for values, reference in zip(scores.T, other.T):
        pairs = values.size * reference.size
        wins = 0
        if mixed:
            if values.dtype.kind == "i":
                values = values[values >= 0].astype(np.uint64)
                reference = reference.astype(np.uint64, copy=False)
            else:
                reference = reference[reference >= 0].astype(np.uint64)
                wins = values.size * (other.shape[0] - reference.size)
                values = values.astype(np.uint64, copy=False)
        ordered = np.sort(reference)
        low = np.searchsorted(ordered, values)
        high = np.searchsorted(ordered, values, side="right")
        results.append((wins + 0.5 * (low + high).sum(dtype=float)) / pairs)
    return float(np.mean(results))


def anchor(value, n_tasks, name):
    """Validate a shared anchor or one value per benchmark task."""
    data = np.asarray(value)
    if data.shape not in ((), (n_tasks,)) or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} must be finite and scalar or have one entry per task.")
    return data.astype(float)


def log_ratios(behavior_probs, target_probs, rewards=None):
    """Accumulate log importance ratios, preserving zero target probability as -inf."""
    behavior = episodes(behavior_probs, "behavior_probs")
    target = episodes(target_probs, "target_probs")
    lengths = list(map(len, behavior))
    if lengths != list(map(len, target)) or (rewards is not None and lengths != list(map(len, rewards))):
        raise ValueError("Rewards and action probabilities must match at every step of every episode.")
    result = []
    for b, p in zip(behavior, target):
        if np.any((b <= 0) | (b > 1)) or np.any((p < 0) | (p > 1)):
            raise ValueError("Logged behavior probabilities must be in (0, 1] and target probabilities in [0, 1].")
        with np.errstate(divide="ignore"):
            result.append(np.cumsum(np.log(p) - np.log(b)))
    return result


def normalized_weights(log_weights):
    """Normalize on a shifted scale so even long trajectories remain usable."""
    largest = np.max(log_weights)
    if np.isneginf(largest):
        raise ValueError("Self-normalization requires positive total importance weight.")
    weights = np.exp(log_weights - largest)
    return weights / weights.sum()


def _ordinary(log_weights, values, count):
    """Compute a signed importance estimate without exponentiating raw weights."""
    magnitude, sign = logsumexp(log_weights, b=values, return_sign=True)
    if sign == 0:
        return 0.0
    with np.errstate(over="ignore"):
        result = sign * np.exp(magnitude - np.log(count))
    if not np.isfinite(result):
        raise ValueError("The ordinary importance estimate exceeds the floating-point range.")
    return float(result)


def _step_denominators(log_weights, steps, lengths):
    """Retain the last weight of completed episodes at later zero-reward steps."""
    totals = np.full(lengths.max(), -np.inf)
    np.logaddexp.at(totals, steps, np.concatenate(log_weights))
    completed = np.full_like(totals, -np.inf)
    np.logaddexp.at(completed, lengths - 1, [row[-1] for row in log_weights])
    totals[1:] = np.logaddexp(totals[1:], np.logaddexp.accumulate(completed[:-1]))
    return totals


def importance_estimate(metric, rewards, logs, gamma):
    """Estimate a target return from logged rewards and action probabilities."""
    gamma = unit_interval(gamma, "gamma")
    if metric in ("TIS", "WIS"):
        final = np.array([row[-1] for row in logs])
        values = returns(rewards, gamma)
        if metric == "WIS":
            return float(np.dot(normalized_weights(final), values))
        return _ordinary(final, values, len(rewards))

    lengths = np.array(list(map(len, rewards)))
    steps = np.concatenate([np.arange(length) for length in lengths])
    prefixes = np.concatenate(logs)
    values = np.concatenate(rewards)
    if metric == "PDIS":
        if gamma == 0:
            return _ordinary(prefixes[steps == 0], values[steps == 0], len(rewards))
        return _ordinary(prefixes + steps * np.log(gamma), values, len(rewards))

    totals = _step_denominators(logs, steps, lengths)
    active = steps == 0 if gamma == 0 else np.ones(steps.size, dtype=bool)
    denom = totals[steps[active]]
    if np.isneginf(denom).any():
        raise ValueError("Self-normalization requires positive total weight at every discounted step.")
    weights = np.exp(prefixes[active] - denom)
    return float(np.dot(weights * gamma ** steps[active], values[active]))
