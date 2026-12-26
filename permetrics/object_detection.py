"""Evaluate scored, class-labelled bounding boxes across images."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import object_detection_util as od


class ObjectDetectionMetric(Evaluator):
    """Match predictions to ordinary, non-crowd targets in descending confidence order.

    Args:
        y_true: One dictionary per image containing boxes and optional labels.
        y_pred: Corresponding dictionaries, including scores.
        box_format: Continuous xyxy, xywh (top-left) or cxcywh coordinates.
        iou_threshold: Minimum overlap for point scores and single-threshold AP.
        score_threshold: Optional minimum confidence for point scores only.
        max_detections: Cap per image and class, or None for all detections.
    """

    SUPPORT = {
        "PS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FBS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MR": {"type": "min", "range": "[0, 1]", "best": "0"},
        "FPPI": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MIOU": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AP50": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AP75": {"type": "max", "range": "[0, 1]", "best": "1"},
        "VOCAP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MAP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AR1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AR10": {"type": "max", "range": "[0, 1]", "best": "1"},
    }

    box_iou = staticmethod(od.box_iou)

    def __init__(self, y_true=None, y_pred=None, *, box_format="xyxy", iou_threshold=0.5, score_threshold=None, max_detections=100):
        super().__init__(y_true, y_pred)
        self.box_format = box_format
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.max_detections = max_detections

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return parallel sequences of validated per-image records."""
        actual = od.records(self.y_true if y_true is None else y_true, self.box_format, False)
        predicted = od.records(self.y_pred if y_pred is None else y_pred, self.box_format, True)
        if len(actual) != len(predicted):
            raise ValueError("Provide the same number of images in y_true and y_pred.")
        return actual, predicted

    def _threshold(self, value):
        return od.iou_thresholds([self.iou_threshold if value is None else value])[0]

    def _point(self, metric, y_true, y_pred, iou_threshold, score_threshold, average, beta=1.0):
        actual, predicted = self.get_processed_data(y_true, y_pred)
        threshold = self._threshold(iou_threshold)
        cutoff = self.score_threshold if score_threshold is None else score_threshold
        if cutoff is not None and (not isinstance(cutoff, (int, float, np.integer, np.floating)) or not np.isfinite(cutoff)):
            raise ValueError("score_threshold must be finite.")
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be positive and finite.")
        labels = dict.fromkeys(label for _, names, _ in actual + predicted for label in names)
        counts = {}
        for label in labels:
            total, matrices, order = od.candidates(actual, predicted, label, self.max_detections, cutoff)
            matched = od.matches(matrices, order, threshold)
            if total or matched.size:
                counts[label] = (total, matched.size, np.count_nonzero(matched), matched.sum())
        if average == "micro":
            return od.point_score(metric, np.sum(list(counts.values()), axis=0) if counts else (0,) * 4, len(actual), beta)
        scores = {k: od.point_score(metric, row, len(actual), beta) for k, row in counts.items()}
        return od.aggregate(scores, average)

    def _curve(self, metric, y_true, y_pred, iou_thresholds, max_detections, average):
        actual, predicted = self.get_processed_data(y_true, y_pred)
        thresholds = od.iou_thresholds(np.linspace(0.5, 0.95, 10) if iou_thresholds is None else iou_thresholds)
        cap = self.max_detections if max_detections is None else max_detections
        scores = {}
        for label in dict.fromkeys(label for _, names, _ in actual for label in names):
            total, matrices, order = od.candidates(actual, predicted, label, cap)
            scores[label] = float(np.mean([od.curve_area(total, od.matches(matrices, order, t), metric) for t in thresholds]))
        return od.aggregate(scores, average)

    def precision_score(self, y_true=None, y_pred=None, *, iou_threshold=None, score_threshold=None, average="micro"):
        """Fraction of retained detections matched to distinct ground-truth boxes."""
        return self._point("PS", y_true, y_pred, iou_threshold, score_threshold, average)

    def recall_score(self, y_true=None, y_pred=None, *, iou_threshold=None, score_threshold=None, average="micro"):
        """Fraction of annotated boxes detected at the operating thresholds."""
        return self._point("RS", y_true, y_pred, iou_threshold, score_threshold, average)

    def f1_score(self, y_true=None, y_pred=None, *, iou_threshold=None, score_threshold=None, average="micro"):
        """Balance missed objects and false detections."""
        return self._point("F1S", y_true, y_pred, iou_threshold, score_threshold, average)

    def fbeta_score(self, y_true=None, y_pred=None, *, iou_threshold=None, score_threshold=None, average="micro", beta=1.0):
        """Emphasize missed objects with beta above one."""
        return self._point("FBS", y_true, y_pred, iou_threshold, score_threshold, average, beta)

    def miss_rate(self, y_true=None, y_pred=None, *, iou_threshold=None, score_threshold=None, average="micro"):
        """Fraction of true objects without a matching detection."""
        return self._point("MR", y_true, y_pred, iou_threshold, score_threshold, average)

    def false_positives_per_image(self, y_true=None, y_pred=None, *, iou_threshold=None, score_threshold=None, average="micro"):
        """Average number of unmatched detections per image."""
        return self._point("FPPI", y_true, y_pred, iou_threshold, score_threshold, average)

    def mean_matched_iou(self, y_true=None, y_pred=None, *, iou_threshold=None, score_threshold=None, average="micro"):
        """Mean overlap among matched pairs only, zero when there is no match."""
        return self._point("MIOU", y_true, y_pred, iou_threshold, score_threshold, average)

    def average_precision(self, y_true=None, y_pred=None, *, iou_threshold=None, max_detections=None, average="macro"):
        """Interpolated precision at 101 recall levels for one IoU threshold."""
        return self._curve("AP", y_true, y_pred, [self._threshold(iou_threshold)], max_detections, average)

    def average_precision_50(self, y_true=None, y_pred=None, *, max_detections=None, average="macro"):
        """Mean 101-point average precision at IoU 0.50 over annotated classes."""
        return self._curve("AP", y_true, y_pred, [0.50], max_detections, average)

    def average_precision_75(self, y_true=None, y_pred=None, *, max_detections=None, average="macro"):
        """Mean 101-point average precision at IoU 0.75 over annotated classes."""
        return self._curve("AP", y_true, y_pred, [0.75], max_detections, average)

    def voc_average_precision(self, y_true=None, y_pred=None, *, iou_threshold=None, max_detections=None, average="macro"):
        """Integrate the precision envelope at every recall change, using the all-points VOC convention."""
        return self._curve("VOCAP", y_true, y_pred, [self._threshold(iou_threshold)], max_detections, average)

    def mean_average_precision(self, y_true=None, y_pred=None, *, iou_thresholds=None, max_detections=None, average="macro"):
        """Average AP over IoU thresholds and annotated classes, with a default cap of 100 detections."""
        return self._curve("AP", y_true, y_pred, iou_thresholds, max_detections, average)

    def average_recall(self, y_true=None, y_pred=None, *, iou_thresholds=None, max_detections=None, average="macro"):
        """Average final recall over IoU thresholds and annotated classes at a chosen detection cap."""
        return self._curve("AR", y_true, y_pred, iou_thresholds, max_detections, average)

    def average_recall_at_1(self, y_true=None, y_pred=None, *, iou_thresholds=None, average="macro"):
        """Average recall with one candidate per image and class."""
        return self._curve("AR", y_true, y_pred, iou_thresholds, 1, average)

    def average_recall_at_10(self, y_true=None, y_pred=None, *, iou_thresholds=None, average="macro"):
        """Average recall with at most ten candidates per image and class."""
        return self._curve("AR", y_true, y_pred, iou_thresholds, 10, average)

    PS = precision_score
    RS = recall_score
    F1S = F1 = f1_score
    FBS = fbeta_score
    MR = miss_rate
    FPPI = false_positives_per_image
    MIOU = mean_iou = mean_matched_iou
    AP = average_precision
    AP50 = average_precision_50
    AP75 = average_precision_75
    VOCAP = voc_average_precision
    MAP = mAP = mean_average_precision
    AR = average_recall
    AR1 = average_recall_at_1
    AR10 = average_recall_at_10
