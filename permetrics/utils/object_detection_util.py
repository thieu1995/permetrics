"""Validate detection records and match finite axis-aligned bounding boxes."""

from collections.abc import Mapping

import numpy as np


def boxes(data, box_format):
    """Convert box coordinates to continuous (left, top, right, bottom) form."""
    if box_format not in ("xyxy", "xywh", "cxcywh"):
        raise ValueError("box_format must be 'xyxy', 'xywh' or 'cxcywh'.")
    values = np.asarray(data)
    if values.shape == (0,):
        return np.empty((0, 4))
    if values.ndim != 2 or values.shape[1] != 4 or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("boxes must have shape (n, 4) and finite numeric coordinates.")
    result = values.astype(float)
    if box_format == "cxcywh":
        result[:, :2] -= result[:, 2:] / 2
    if box_format != "xyxy":
        result[:, 2:] += result[:, :2]
    if np.any(result[:, 2:] <= result[:, :2]):
        raise ValueError("Boxes must have positive width and height.")
    return result


def box_iou(first, second, box_format="xyxy"):
    """Return all pairwise intersection-over-union values using continuous coordinates."""
    a, b = boxes(first, box_format), boxes(second, box_format)
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:], b[:, 2:])
    intersection = np.prod(np.maximum(hi - lo, 0), axis=-1)
    areas_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    areas_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return intersection / (areas_a[:, None] + areas_b - intersection)


def records(data, box_format, predicted):
    """Return one tuple of boxes, class labels and scores per image."""
    if isinstance(data, Mapping):
        data = [data]
    if not isinstance(data, (tuple, list)) or not data:
        raise ValueError("Provide a detection dictionary or a nonempty sequence of dictionaries.")
    output = []
    for image in data:
        if not isinstance(image, Mapping) or "boxes" not in image:
            raise ValueError("Each image needs a boxes field.")
        if any(np.any(image.get(key, False)) for key in ("ignore", "iscrowd", "difficult")):
            raise ValueError("Crowd, difficult and ignored annotations are unsupported.")
        coords = boxes(image["boxes"], box_format)
        n = len(coords)
        labels = np.asarray(image.get("labels", np.zeros(n, dtype=int)), dtype=object)
        if labels.shape != (n,) or any(not isinstance(v, (int, str, np.integer)) or isinstance(v, bool) for v in labels):
            raise ValueError("Provide one integer or string class label per box.")
        scores = np.asarray(image.get("scores", []) if predicted else np.ones(n))
        if scores.shape != (n,) or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all():
            raise ValueError("Provide one finite confidence score per predicted box.")
        output.append((coords, labels, scores.astype(float)))
    return output


def iou_thresholds(values):
    """Validate a nonempty set of overlap cutoffs."""
    x = np.asarray(values)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "iuf" or not np.all((x > 0) & (x <= 1)) or np.unique(x).size != x.size:
        raise ValueError("IoU thresholds must be distinct finite numbers in (0, 1].")
    return x.astype(float)


def candidates(actual, predicted, label, max_detections, cutoff=None):
    """Build per-image overlap matrices and a global stable confidence order for a class."""
    if max_detections is not None and (isinstance(max_detections, bool) or not isinstance(max_detections, (int, np.integer)) or max_detections <= 0):
        raise ValueError("max_detections must be a positive integer or None.")
    overlaps, confidence = [], []
    total = 0
    for (truth, names, _), (boxes_, labels, scores) in zip(actual, predicted):
        references = truth[names == label]
        total += len(references)
        keep = labels == label
        if cutoff is not None:
            keep &= scores >= cutoff
        selected = np.flatnonzero(keep)
        order = selected[np.argsort(-scores[selected], kind="stable")[:max_detections]]
        overlaps.append(box_iou(boxes_[order], references))
        confidence.extend(scores[order])
    return total, overlaps, np.argsort(-np.asarray(confidence), kind="stable")


def matches(overlaps, order, threshold):
    """Greedily assign detections to unused targets within the same image and class."""
    matched = np.zeros(len(order))
    offset = 0
    for matrix in overlaps:
        used = np.zeros(matrix.shape[1], dtype=bool)
        for row in matrix:
            possible = np.flatnonzero(~used & (row >= threshold))
            if possible.size:
                best = possible[np.argmax(row[possible])]
                used[best] = True
                matched[offset] = row[best]
            offset += 1
    return matched[order]


def curve_area(total, matched, method):
    """Compute interpolated AP or final recall for one class and threshold."""
    if not total or not len(matched):
        return 0.0
    tp = np.cumsum(matched > 0)
    recall = tp / total
    if method == "AR":
        return float(recall[-1])
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    if method == "VOCAP":
        return float(np.dot(np.diff(recall, prepend=0), envelope))
    levels = np.linspace(0, 1, 101)
    indices = np.searchsorted(recall, levels)
    return float(np.mean(np.r_[envelope, 0][indices]))


def point_score(metric, counts, n_images, beta):
    """Evaluate one row or pooled counts at an operating point."""
    actual, predicted, tp, overlap = counts
    if metric == "FPPI":
        return float((predicted - tp) / n_images)
    if metric == "MR":
        return float((actual - tp) / actual) if actual else 0.0
    if not tp:
        return 0.0
    if metric == "MIOU":
        return float(overlap / tp)
    if metric == "PS":
        return float(tp / predicted)
    if metric == "RS":
        return float(tp / actual)
    a, b = (1.0, beta ** 2) if beta <= 1 else ((1 / beta) ** 2, 1.0)
    return float((a + b) * tp / (b * actual + a * predicted))


def aggregate(scores, average):
    """Macro-average the evaluated classes or preserve their labels."""
    if average is None:
        return scores
    if average != "macro":
        raise ValueError("Use macro or None for curves, or additionally micro for point metrics.")
    return float(np.mean(list(scores.values()))) if scores else 0.0
