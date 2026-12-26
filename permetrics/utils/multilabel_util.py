"""Input validation and shared calculations for multi-label evaluation."""

import numpy as np
from scipy import sparse

from permetrics.utils import classifier_util as cu


def _label_list(values, name):
    if not isinstance(values, (tuple, list, set, frozenset, np.ndarray)):
        raise ValueError(f"{name} must be a collection of label IDs.")
    ids = list(values)
    for label in ids:
        if not isinstance(label, (str, int, np.integer)) or isinstance(label, bool):
            raise ValueError("Label IDs must be strings or integers.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate label in {name}.")
    return ids


def _vocabulary(labels):
    if labels is None:
        return None
    if isinstance(labels, (set, frozenset)):
        raise ValueError("labels must specify a column order.")
    names = _label_list(labels, "labels")
    if not names:
        raise ValueError("labels must not be empty.")
    return names


def _label_rows(data, name):
    if not isinstance(data, (tuple, list, np.ndarray)) or (isinstance(data, np.ndarray) and data.ndim == 0) or not len(data):
        raise ValueError(f"{name} must contain at least one collection of label IDs.")
    return [_label_list(row, name) for row in data]


def _encode(rows, columns):
    indices, indptr = [], [0]
    for row in rows:
        try:
            indices.extend(columns[label] for label in row)
        except KeyError as exc:
            raise ValueError(f"Unknown label {exc.args[0]!r}. Include it in labels.") from exc
        indptr.append(len(indices))
    return sparse.csr_matrix((np.ones(len(indices), dtype=bool), indices, indptr), shape=(len(rows), len(columns)))


def _from_label_sets(y_true, y_pred, labels):
    targets = _label_rows(y_true, "y_true")
    predictions = _label_rows(y_pred, "y_pred")
    if len(targets) != len(predictions):
        raise ValueError("y_true and y_pred must have the same number of samples.")
    if labels is None:
        vocabulary = set().union(*targets, *predictions)
        if not vocabulary:
            raise ValueError("Pass labels when all label sets are empty.")
        labels = sorted(vocabulary, key=lambda x: (isinstance(x, str), x))
    columns = {name: index for index, name in enumerate(labels)}
    return _encode(targets, columns), _encode(predictions, columns), labels


def _matrix(values, name, binary):
    if sparse.issparse(values):
        matrix = sparse.csr_matrix(values, copy=True)
        matrix.sum_duplicates()
        entries = matrix.data
    else:
        matrix = entries = np.asarray(values)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError(f"{name} must be a non-empty 2D matrix of samples by labels.")
    if entries.dtype.kind not in "biuf" or not np.isfinite(entries).all():
        raise ValueError(f"{name} must contain finite real values.")
    if binary or sparse.issparse(matrix):
        if not np.all((entries == 0) | (entries == 1)):
            raise ValueError(f"{name} must contain binary indicators (0 or 1).")
        matrix = matrix.astype(bool, copy=False)
    return matrix


def format_multilabel_data(y_true, y_pred, labels, input_format):
    """Align columns without collapsing multiple positive labels into one class."""
    names = _vocabulary(labels)
    if input_format == "labels":
        return _from_label_sets(y_true, y_pred, names)
    if input_format != "indicator":
        raise ValueError("input_format must be 'indicator' or 'labels'.")
    target = _matrix(y_true, "y_true", binary=True)
    prediction = _matrix(y_pred, "y_pred", binary=False)
    if target.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if names is not None and len(names) != target.shape[1]:
        raise ValueError("labels must contain one name per column.")
    return target, prediction, names if names is not None else range(target.shape[1])


def decisions(prediction, threshold):
    """Apply a scalar or per-label threshold to scores. Sparse inputs are binary."""
    values = np.asarray(threshold)
    if (values.ndim > 1 or (values.ndim == 1 and values.size != prediction.shape[1])
            or values.dtype.kind not in "iuf" or not np.isfinite(values).all()):
        raise ValueError("threshold must be a finite number or one value per label.")
    if sparse.issparse(prediction):
        if np.any((values <= 0) | (values > 1)):
            raise ValueError("Binary sparse or label inputs require thresholds in (0, 1].")
        return prediction
    return prediction >= values


def sample_weights(weights, n_samples):
    """Validate optional non-negative sample weights."""
    if weights is None:
        return None
    values = np.asarray(weights)
    if (values.shape != (n_samples,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
            or np.any(values < 0) or not np.any(values > 0)):
        raise ValueError("sample_weight requires one finite non-negative value per sample and a positive sum.")
    return values.astype(float, copy=False)


def _weighted_negatives(union, weights):
    """Keep the sparse path sparse even when a column has no true negatives."""
    if not sparse.issparse(union):
        return (~union).T @ weights
    union = union.tocsc()
    union.eliminate_zeros()
    total = weights.sum()
    tn = total - union.T @ weights
    # Subtracting nearly equal sums can invent a negative case with tiny weight.
    # Sum absent rows directly for the affected columns.
    for column in np.flatnonzero(tn <= total * len(weights) * np.finfo(float).eps):
        start, end = union.indptr[column:column + 2]
        absent = np.ones(len(weights), dtype=bool)
        absent[union.indices[start:end]] = False
        tn[column] = weights[absent].sum()
    return tn


def confusion_counts(target, predicted, samplewise=False, weights=None):
    """Return true positives, false positives, false negatives and true negatives."""
    is_sparse = sparse.issparse(target) or sparse.issparse(predicted)
    if is_sparse:
        target = sparse.csr_matrix(target, dtype=bool)
        predicted = sparse.csr_matrix(predicted, dtype=bool)
        matches = target.multiply(predicted)
    else:
        matches = target & predicted
    if weights is not None and not samplewise:
        # Sum disjoint events directly so rounding cannot change a zero denominator.
        union = target.maximum(predicted) if is_sparse else target | predicted
        tp = matches.T @ weights
        fp = (predicted != matches).T @ weights
        fn = (target != matches).T @ weights
        return tp, fp, fn, _weighted_negatives(union, weights)

    def count(matrix):
        return np.asarray(matrix.sum(axis=1 if samplewise else 0)).ravel()

    tp = count(matches)
    fp, fn = count(predicted) - tp, count(target) - tp
    tn = target.shape[1 if samplewise else 0] - tp - fp - fn
    counts = tp, fp, fn, tn
    return counts if weights is None else tuple(values * weights for values in counts)


def safe_ratio(numerator, denominator, zero_division):
    """Apply the configured value only where a ratio has a zero denominator."""
    result = np.full_like(denominator, zero_division, dtype=float)
    return np.divide(numerator, denominator, where=denominator != 0, out=result)


def _fbeta(tp, fp, fn, beta, zero_division):
    if isinstance(beta, bool) or not isinstance(beta, (int, float, np.integer, np.floating)) or not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be a finite non-negative number.")
    # Invert large beta values to avoid overflow in beta squared.
    a, b = (1.0, float(beta) ** 2) if beta <= 1 else ((1 / float(beta)) ** 2, 1.0)
    return safe_ratio((a + b) * tp, (a + b) * tp + a * fp + b * fn, zero_division)


def score_counts(metric, counts, zero_division, beta):
    """Compute one binary score for each row, column or pooled contingency table."""
    tp, fp, fn, tn = (np.asarray(x, dtype=float) for x in counts)

    def ratio(a, b):
        return safe_ratio(a, b, zero_division)

    if metric == "PS":
        return ratio(tp, tp + fp)
    if metric == "RS":
        return ratio(tp, tp + fn)
    if metric == "SS":
        return ratio(tn, tn + fp)
    if metric == "NPV":
        return ratio(tn, tn + fn)
    if metric == "JSI":
        return ratio(tp, tp + fp + fn)
    if metric == "FBS":
        return _fbeta(tp, fp, fn, beta, zero_division)
    if metric == "BAS":
        return (ratio(tp, tp + fn) + ratio(tn, tn + fp)) / 2
    if metric == "GMS":
        return np.sqrt(ratio(tp, tp + fn) * ratio(tn, tn + fp))
    if metric == "MCC":
        return ratio(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if metric == "CKS":
        return ratio(2 * (tp * tn - fp * fn), (tp + fp) * (fp + tn) + (tp + fn) * (fn + tn))
    raise ValueError(f"Unknown count metric {metric!r}.")


def reduce_values(values, average, names, support, weights, zero_division):
    """Combine scores after per-sample or per-label calculations."""
    if average is None:
        return dict(zip(names, values.tolist()))
    if average == "samples":
        return float(np.average(values, weights=weights))
    if average == "weighted":
        return float(np.average(values, weights=support)) if np.any(support) else float(zero_division)
    if average == "macro":
        return float(np.mean(values))
    raise ValueError("average must be 'micro', 'macro', 'weighted', 'samples' or None.")


def reduce_samples(values, weights, multi_output):
    """Keep row order for raw scores and apply weights only to the overall mean."""
    if multi_output == "raw_values":
        return np.asarray(values, dtype=float)
    if multi_output not in ("uniform_average", None):
        raise ValueError("multi_output must be 'uniform_average' or 'raw_values'.")
    return float(np.average(values, weights=None if weights is None else weights / weights.max()))


def _score_groups(target, scores, weights=None):
    """Group equal scores in ascending order, preserving integer score precision."""
    _, groups = np.unique(scores, return_inverse=True)
    positives = np.bincount(groups, weights=target if weights is None else target * weights)
    negatives = np.bincount(groups, weights=~target if weights is None else ~target * weights)
    return positives, negatives


def _curve_score(target, scores, weights, metric, zero_division):
    """Binary AP or ROC AUC with sample weights and grouped ties."""
    if metric == "APS" and weights is None:
        return cu.calculate_average_precision_score(target, scores) if target.any() else zero_division
    positives, negatives = _score_groups(target, scores, weights)
    if not positives.sum():
        return zero_division
    if metric == "APS":
        tp = np.cumsum(positives[::-1])
        total = tp + np.cumsum(negatives[::-1])
        precision = safe_ratio(tp, total, 0)
        return np.dot(positives[::-1], precision) / positives.sum()
    if not negatives.sum():
        return zero_division
    wins = np.cumsum(negatives) - 0.5 * negatives
    return np.dot(positives, wins) / (positives.sum() * negatives.sum())


def curve_scores(target, scores, names, metric, average, weights, zero_division):
    """Apply binary AP or AUC across the requested multi-label axis."""
    if average == "micro":
        flat_weights = None if weights is None else np.repeat(weights, target.shape[1])
        return float(_curve_score(target.ravel(), scores.ravel(), flat_weights, metric, zero_division))
    if average == "samples":
        values = [_curve_score(y, s, None, metric, zero_division) for y, s in zip(target, scores)]
        return reduce_samples(values, weights, None)
    values = [_curve_score(y, s, weights, metric, zero_division) for y, s in zip(target.T, scores.T)]
    support = target.sum(axis=0) if weights is None else target.T @ weights
    return reduce_values(np.asarray(values, dtype=float), average, names, support, weights, zero_division)


def ranking_loss(target, scores):
    """Count inversions including ties without constructing a label-by-label matrix."""
    if not target.any() or target.all():
        return 0.0
    positives, negatives = _score_groups(target, scores)
    higher_or_equal = np.cumsum(negatives[::-1])[::-1]
    return np.dot(positives, higher_or_equal) / (positives.sum() * negatives.sum())


def coverage_error(target, scores):
    """Maximal rank of the lowest-scoring relevant label, with zero for empty sets."""
    return np.count_nonzero(scores >= scores[target].min()) if target.any() else 0


def label_ranking_average_precision(target, scores):
    """Within-row AP with the LRAP convention for empty label sets."""
    return cu.calculate_average_precision_score(target, scores) if target.any() else 1.0


def probability_loss(target, probabilities, metric):
    """Mean independent Bernoulli loss over labels for each sample."""
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be in [0, 1].")
    probabilities = probabilities.astype(float, copy=False)
    if metric == "BSL":
        return np.mean((probabilities - target) ** 2, axis=1)
    correct = np.where(target, probabilities, 1 - probabilities)
    return -np.mean(np.log(np.maximum(correct, np.finfo(float).eps)), axis=1)
