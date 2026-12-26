"""Validate probabilistic predictions and construct reliability diagrams."""

import numpy as np


def probabilities(y_true, y_pred):
    """Return a binary or one-hot target aligned with each probability."""
    labels, pred = np.asarray(y_true), np.asarray(y_pred)
    if pred.ndim not in (1, 2) or not pred.size or pred.dtype.kind not in "biuf" or not np.all((0 <= pred) & (pred <= 1)):
        raise ValueError("y_pred must be a nonempty probability vector or matrix with values in [0, 1].")
    if labels.dtype.kind not in "biuf" or not np.isfinite(labels).all():
        raise ValueError("Provide numeric class indices or a one-hot matrix.")
    pred = pred.astype(float)
    if pred.ndim == 1:
        if labels.shape != pred.shape or not np.isin(labels, [0, 1]).all():
            raise ValueError("Provide one binary label per probability.")
        return labels.astype(float), pred
    if pred.shape[1] < 2 or not np.allclose(pred.sum(axis=1), 1, atol=1e-7, rtol=0):
        raise ValueError("Each row needs at least two probabilities summing to one.")
    if labels.shape == pred.shape and np.isin(labels, [0, 1]).all() and np.all(labels.sum(axis=1) == 1):
        return labels.astype(float), pred
    if labels.shape != (len(pred),) or not np.isin(labels, np.arange(pred.shape[1])).all():
        raise ValueError("Labels must be one-hot rows or class indices in [0, n_classes).")
    truth = np.zeros_like(pred)
    truth[np.arange(len(pred)), labels.astype(int)] = 1.0
    return truth, pred


def binary_event(truth, pred, mode):
    """Select the positive event or correctness of the highest-probability class."""
    if mode == "auto":
        mode = "positive" if pred.ndim == 1 else "top_label"
    if mode == "positive":
        if pred.ndim == 1:
            return truth, pred
        if pred.shape[1] == 2:
            return truth[:, 1], pred[:, 1]
    if mode != "top_label":
        raise ValueError("mode must be 'auto', 'top_label' or 'positive' (binary only).")
    if pred.ndim == 1:
        return (truth == (pred > 0.5)).astype(float), np.maximum(pred, 1 - pred)
    rows, indices = np.arange(len(pred)), np.argmax(pred, axis=1)
    return truth[rows, indices], pred[rows, indices]


def check_bins(n_bins):
    """Require a positive integer number of bins."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")


def bin_means(truth, pred, n_bins, strategy):
    """Return means and counts in nonempty, right-closed probability intervals."""
    check_bins(n_bins)
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    elif strategy == "quantile":
        edges = np.percentile(pred, np.linspace(0, 100, n_bins + 1))
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'.")
    index = np.searchsorted(edges[1:-1], pred)
    counts = np.bincount(index)
    mask = counts > 0
    frequency = np.bincount(index, weights=truth)[mask] / counts[mask]
    confidence = np.bincount(index, weights=pred)[mask] / counts[mask]
    return frequency, confidence, counts[mask]


def classwise(truth, pred, n_bins, adaptive):
    """Average one-vs-rest gaps across classes."""
    check_bins(n_bins)
    if pred.ndim == 1:
        pred, truth = np.column_stack((1 - pred, pred)), np.column_stack((1 - truth, truth))
    scores = []
    for target, prob in zip(truth.T, pred.T):
        if adaptive:
            order = np.argsort(prob, kind="stable")
            bins = np.array_split((prob - target)[order], min(n_bins, len(prob)))
            scores.append(np.mean([abs(row.mean()) for row in bins]))
        else:
            freq, conf, counts = bin_means(target, prob, n_bins, "uniform")
            scores.append(np.average(np.abs(freq - conf), weights=counts))
    return float(np.mean(scores))
