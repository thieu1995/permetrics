"""Probability masses and comparison on ordered one-dimensional supports."""

import numpy as np
from scipy.special import kl_div, xlogy


def masses(data, name, normalize):
    """Make rows of probabilities from aligned nonnegative counts or masses."""
    values = np.asarray(data)
    if (values.ndim not in (1, 2) or not values.size or values.dtype.kind not in "biuf"
            or not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError(f"{name} must be a nonempty vector or matrix of finite nonnegative masses.")
    rows = np.atleast_2d(values.astype(float))
    maximum = rows.max(axis=1, keepdims=True)
    if np.any(maximum == 0):
        raise ValueError("Each distribution must have positive mass.")
    if not normalize and (np.any(maximum > 1) or not np.allclose(rows.sum(axis=1), 1, atol=1e-12, rtol=1e-9)):
        raise ValueError("Probabilities must sum to one when normalize=False.")
    scaled = rows / maximum
    return scaled / scaled.sum(axis=1, keepdims=True)


def samples(data, name):
    """Validate a vector of real observations or support coordinates."""
    values = np.asarray(data)
    if values.ndim != 1 or not values.size or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a nonempty vector of finite observations.")
    return values


def ordered_score(p, q, metric, support):
    """Integrate piecewise constant CDF gaps between consecutive positions."""
    if support is None:
        widths = 1
    else:
        positions = samples(support, "support")
        if len(positions) != p.shape[1] or len(np.unique(positions)) != len(positions):
            raise ValueError("support must contain one distinct position per bin.")
        order = np.argsort(positions)
        p, q = p[:, order], q[:, order]
        # Subtract sorted integers before conversion to float to retain small gaps above 2**53.
        if positions.dtype.kind in "iu":
            widths = np.diff(positions[order].astype(np.uint64)).astype(float)
        else:
            widths = np.diff(positions[order].astype(float))
    gap = np.cumsum(p - q, axis=1)
    if metric == "KS":
        return np.max(np.abs(gap), axis=1)
    # Both CDFs equal one once neither distribution has any mass left.
    # An empty support extension must not amplify a prefix rounding error.
    empty = (p[:, :0:-1] == 0) & (q[:, :0:-1] == 0)
    np.copyto(gap[:, :-1], 0.0, where=np.logical_and.accumulate(empty, axis=1)[:, ::-1])
    if metric == "WD":
        return np.sum(np.abs(gap[:, :-1]) * widths, axis=1)
    return np.sqrt(2 * np.sum(gap[:, :-1] ** 2 * widths, axis=1))


def information(p, q, metric, base):
    """Information measures in the requested logarithm base with no smoothing."""
    if (not isinstance(base, (int, float, np.integer, np.floating)) or not np.isfinite(base) or base <= 1):
        raise ValueError("base must be a finite number greater than one.")

    def kl(a, b):
        # The linear terms in the generalized KL cancel for normalized rows.
        return np.maximum(kl_div(a, b).sum(axis=1), 0) / np.log(base)

    if metric == "KLD":
        return kl(p, q)
    if metric == "RKLD":
        return kl(q, p)
    if metric == "JD":
        return kl(p, q) + kl(q, p)
    if metric == "CE":
        return -xlogy(p, q).sum(axis=1) / np.log(base)
    middle = (p + q) / 2
    divergence = (kl(p, middle) + kl(q, middle)) / 2
    return np.sqrt(divergence) if metric == "JSDIST" else divergence


def bin_score(p, q, metric):
    """Compare corresponding masses independently of bin locations."""
    delta = np.abs(p - q)
    if metric in ("L1", "TVD"):
        return delta.sum(axis=1) / (2 if metric == "TVD" else 1)
    if metric == "L2":
        return np.linalg.norm(delta, axis=1)
    if metric == "LINF":
        return delta.max(axis=1)
    if metric == "HI":
        return np.minimum(p, q).sum(axis=1)
    if metric == "COS":
        similarity = (p * q).sum(axis=1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1))
        return np.minimum(similarity, 1)
    if metric == "HD":
        return np.linalg.norm(np.sqrt(p) - np.sqrt(q), axis=1) / np.sqrt(2)
    if metric in ("BC", "BD"):
        coefficient = np.minimum((np.sqrt(p) * np.sqrt(q)).sum(axis=1), 1)
        with np.errstate(divide="ignore"):
            return coefficient if metric == "BC" else -np.log(coefficient)
    if metric == "CHI2":
        terms = np.divide(delta ** 2, q, out=np.zeros_like(q), where=q > 0)
        terms[(p > 0) & (q == 0)] = np.inf
    else:
        terms = np.divide(delta, p + q, out=np.zeros_like(p), where=p + q > 0)
        if metric == "TD":
            terms *= delta
    return terms.sum(axis=1)
