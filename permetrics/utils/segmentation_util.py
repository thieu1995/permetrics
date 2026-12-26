"""Mask validation, class reductions and physical surface distances."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def parameter(value, name):
    """Check a nonnegative finite scalar."""
    data = np.asarray(value)
    if data.ndim or data.dtype.kind not in "iuf" or not np.isfinite(data) or data < 0:
        raise ValueError(f"{name} must be a nonnegative finite number.")
    return float(data)


def masks(y_true, y_pred, threshold, ignore_index):
    """Validate aligned label maps or threshold a binary probability map."""
    target, prediction = np.asarray(y_true), np.asarray(y_pred)
    if not target.size or target.ndim < 2 or target.shape != prediction.shape:
        raise ValueError("Provide nonempty label maps of identical shape with at least two dimensions.")
    if ignore_index is not None and not isinstance(ignore_index, (int, np.integer)):
        raise ValueError("ignore_index must be an integer.")
    valid = np.ones(target.shape, dtype=bool) if ignore_index is None else target != ignore_index
    if not valid.any():
        raise ValueError("At least one valid pixel is required.")
    for values in (target, prediction):
        if values.dtype.kind not in "biuf" or not np.isfinite(values[valid]).all():
            raise ValueError("Masks must contain finite numeric values at valid sites.")
    if threshold is not None:
        cutoff = parameter(threshold, "threshold")
        if (cutoff > 1 or not np.isin(target[valid], [0, 1]).all()
                or np.any((prediction[valid] < 0) | (prediction[valid] > 1))):
            raise ValueError("Thresholding requires binary targets and probabilities in [0, 1].")
        prediction = prediction >= cutoff
    for values in (target, prediction):
        if values.dtype.kind == "f" and not np.equal(values[valid], np.floor(values[valid])).all():
            raise ValueError("Label maps must be integral. Set threshold for binary probabilities.")
    return target, prediction, valid


def classes(target, predicted, valid, labels, include_background):
    """Use the union of observed classes unless an explicit class list is supplied."""
    if labels is not None:
        names = np.asarray(labels)
        if names.ndim != 1 or not names.size or names.dtype.kind not in "iu" or len(np.unique(names)) != names.size:
            raise ValueError("labels must be a nonempty sequence of distinct integer class IDs.")
        return names
    names = np.union1d(target[valid], predicted[valid])
    if not include_background:
        names = names[names != 0]
    return names if names.size else np.array([1])


def counts(target, predicted, valid, names):
    """Return one-vs-rest pixel counts for the selected classes."""
    actual = target[valid]
    pred = predicted[valid]
    tp = np.array([np.count_nonzero((actual == c) & (pred == c)) for c in names], dtype=float)
    fp = np.array([np.count_nonzero(pred == c) for c in names]) - tp
    fn = np.array([np.count_nonzero(actual == c) for c in names]) - tp
    return tp, fp, fn, len(actual) - tp - fp - fn


def reduce_classes(values, names, average, support):
    """Report separate class results or a mean across classes."""
    if average is None:
        return dict(zip(names.tolist(), values.tolist()))
    if average == "macro":
        return float(np.mean(values))
    if average == "weighted":
        active = support > 0
        if active.any():
            return float(np.average(values[active], weights=support[active]))
        return float(np.mean(values))
    raise ValueError("Use 'macro', 'weighted' or None for class scores.")


def sampling(spacing, ndim):
    """Accept an isotropic step or one physical step per spatial axis."""
    values = np.asarray(spacing)
    if values.ndim == 0:
        values = np.repeat(values, ndim)
    if values.shape != (ndim,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("spacing must give a positive finite step for every spatial axis.")
    return values.astype(float)


def surface_score(target, pred, valid, spacing, metric, tolerance):
    """Measure nearest boundary-site distances with face connectivity."""
    # Ignored neighbors do not create an artificial boundary around missing labels.
    def boundary(mask):
        foreground = mask & valid
        edge = foreground & ~binary_erosion(foreground | ~valid)
        # A foreground island entirely surrounded by ignored sites has no observable edge.
        return edge if edge.any() else foreground

    actual, estimated = boundary(target), boundary(pred)
    if not actual.any() or not estimated.any():
        equal = actual.any() == estimated.any()
        if metric in ("NSD", "BF1"):
            return float(equal)
        return 0.0 if equal else np.inf
    forward = distance_transform_edt(~actual, sampling=spacing)[estimated]
    if metric == "ASD":
        return forward.mean()
    backward = distance_transform_edt(~estimated, sampling=spacing)[actual]
    if metric == "BF1":
        precision = np.mean(forward <= tolerance)
        recall = np.mean(backward <= tolerance)
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both = np.concatenate((forward, backward))
    if metric == "HD":
        return both.max()
    if metric == "HD95":
        return np.percentile(both, 95)
    if metric == "ASSD":
        return both.mean()
    return np.mean(both <= tolerance)
