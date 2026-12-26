"""Evaluate semantic segmentation masks and their boundaries."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import segmentation_util as su
from permetrics.utils.multilabel_util import safe_ratio, score_counts


class SegmentationMetric(Evaluator):
    """Evaluate one image or volume with spatial axes only.

    Args:
        y_true: Integer reference label map, 0 for background.
        y_pred: Matching label map or binary foreground probabilities when threshold is set.
        labels: Explicit class IDs to evaluate, overriding include_background.
        include_background: Include label 0 in inferred class scores, default False.
        ignore_index: Exclude sites with this reference label from evaluation.
        threshold: Inclusive probability cutoff for binary segmentation.
        spacing: Positive physical step per spatial axis, default 1.
        zero_division: Fallback for undefined overlap ratios, either 0 or 1.

    PA and FWIOU always cover all valid labels. For per-class metrics use
    average=None for a dictionary, "macro" for equal weights or "weighted"
    for support weights. Pixel counts can also be pooled with "micro".
    """

    SUPPORT = {
        "PA": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FWIOU": {"type": "max", "range": "[0, 1]", "best": "1"},
        "DICE": {"type": "max", "range": "[0, 1]", "best": "1"},
        "IOU": {"type": "max", "range": "[0, 1]", "best": "1"},
        "VOE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "PS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "SS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FBS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "TI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "VS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RVD": {"type": "unknown", "range": "(-inf, +inf)", "best": "0"},
        "GDS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "HD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "HD95": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "ASD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "ASSD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "NSD": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BF1": {"type": "max", "range": "[0, 1]", "best": "1"},
    }

    def __init__(self, y_true=None, y_pred=None, *, labels=None, include_background=False, ignore_index=None,
                 threshold=None, spacing=1, zero_division=0):
        super().__init__(y_true, y_pred)
        if not isinstance(include_background, (bool, np.bool_)):
            raise ValueError("include_background must be boolean.")
        if not np.isscalar(zero_division) or zero_division not in (0, 1):
            raise ValueError("zero_division must be 0 or 1.")
        self.labels = labels
        self.include_background = include_background
        self.ignore_index = ignore_index
        self.threshold = threshold
        self.spacing = spacing
        self.zero_division = float(zero_division)

    def get_processed_data(self, y_true=None, y_pred=None, threshold=None):
        """Return the two masks and the mask of valid reference sites."""
        return su.masks(self.y_true if y_true is None else y_true, self.y_pred if y_pred is None else y_pred,
                        self.threshold if threshold is None else threshold, self.ignore_index)

    def _classes(self, y_true, y_pred, threshold):
        target, pred, valid = self.get_processed_data(y_true, y_pred, threshold)
        names = su.classes(target, pred, valid, self.labels, self.include_background)
        return names, su.counts(target, pred, valid, names)

    def _overlap(self, metric, y_true, y_pred, average, threshold, alpha=0.5, beta=1):
        names, counts = self._classes(y_true, y_pred, threshold)
        if average == "micro":
            counts = tuple(v.sum() for v in counts)
        tp, fp, fn, tn = counts
        if metric == "TI":
            alpha, beta = su.parameter(alpha, "alpha"), su.parameter(beta, "beta")
            if not (alpha or beta):
                raise ValueError("At least one Tversky penalty must be positive.")
            values = safe_ratio(tp, tp + alpha * fp + beta * fn, self.zero_division)
        elif metric == "VOE":
            values = safe_ratio(fp + fn, tp + fp + fn, self.zero_division)
        elif metric == "VS":
            total = 2 * tp + fp + fn
            values = safe_ratio(total - abs(fp - fn), total, self.zero_division)
        elif metric == "RVD":
            values = safe_ratio(fp - fn, tp + fn, self.zero_division)
        else:
            values = score_counts(metric, counts, self.zero_division, beta)
        if average == "micro":
            return float(values)
        return su.reduce_classes(values, names, average, tp + fn)

    def _surface(self, metric, y_true, y_pred, average, threshold, spacing, tolerance=0):
        target, pred, valid = self.get_processed_data(y_true, y_pred, threshold)
        names = su.classes(target, pred, valid, self.labels, self.include_background)
        steps = su.sampling(self.spacing if spacing is None else spacing, target.ndim)
        tolerance = su.parameter(tolerance, "tolerance")
        values = [su.surface_score(target == c, pred == c, valid, steps, metric, tolerance) for c in names]
        support = np.array([np.count_nonzero(target[valid] == c) for c in names])
        return su.reduce_classes(np.asarray(values), names, average, support)

    def pixel_accuracy(self, y_true=None, y_pred=None, *, threshold=None):
        """Fraction of correctly labeled valid pixels across all classes, including background."""
        target, pred, valid = self.get_processed_data(y_true, y_pred, threshold)
        return float(np.mean(target[valid] == pred[valid]))

    def frequency_weighted_iou(self, y_true=None, y_pred=None, *, threshold=None):
        """Weight IoU by true pixel frequency over all valid classes, including background."""
        target, pred, valid = self.get_processed_data(y_true, y_pred, threshold)
        names = np.unique(target[valid])
        tp, fp, fn, _ = su.counts(target, pred, valid, names)
        return float(np.average(tp / (tp + fp + fn), weights=tp + fn))

    def dice_score(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Measure overlap relative to the sum of true and predicted foreground volumes."""
        return self._overlap("FBS", y_true, y_pred, average, threshold)

    def intersection_over_union(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Divide intersection size by union size, also known as the Jaccard index."""
        return self._overlap("JSI", y_true, y_pred, average, threshold)

    def volumetric_overlap_error(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Fraction of the union outside the intersection."""
        return self._overlap("VOE", y_true, y_pred, average, threshold)

    def precision_score(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Fraction of predicted foreground pixels that lie in the reference mask."""
        return self._overlap("PS", y_true, y_pred, average, threshold)

    def recall_score(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Fraction of reference foreground pixels recovered by the prediction."""
        return self._overlap("RS", y_true, y_pred, average, threshold)

    def specificity_score(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Fraction of pixels outside the reference class that remain outside the prediction."""
        return self._overlap("SS", y_true, y_pred, average, threshold)

    def fbeta_score(self, y_true=None, y_pred=None, beta=1.0, *, average="macro", threshold=None):
        """Weight recall more heavily when beta exceeds one."""
        return self._overlap("FBS", y_true, y_pred, average, threshold, beta=beta)

    def tversky_index(self, y_true=None, y_pred=None, alpha=0.5, beta=0.5, *, average="macro", threshold=None):
        """Use alpha to penalize false positives and beta to penalize false negatives."""
        return self._overlap("TI", y_true, y_pred, average, threshold, alpha, beta)

    def volumetric_similarity(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Compare mask volumes without considering their locations."""
        return self._overlap("VS", y_true, y_pred, average, threshold)

    def relative_volume_difference(self, y_true=None, y_pred=None, *, average="macro", threshold=None):
        """Signed relative volume error, positive for oversegmentation."""
        return self._overlap("RVD", y_true, y_pred, average, threshold)

    def generalized_dice_score(self, y_true=None, y_pred=None, *, weight_type="square", threshold=None):
        """Combine classes using inverse squared reference volumes by default."""
        if weight_type not in ("square", "simple", "uniform"):
            raise ValueError("weight_type must be 'square', 'simple' or 'uniform'.")
        _, (tp, fp, fn, _) = self._classes(y_true, y_pred, threshold)
        volumes = tp + fn
        power = {"square": 2, "simple": 1, "uniform": 0}[weight_type]
        # Give absent reference classes the largest finite weight to penalize false positives.
        minimum = volumes[volumes > 0].min() if volumes.any() else 1
        weight = np.where(volumes > 0, volumes, minimum) ** (-power)
        return float(safe_ratio(2 * (weight @ tp), weight @ (2 * tp + fp + fn), self.zero_division))

    def hausdorff_distance(self, y_true=None, y_pred=None, *, average="macro", threshold=None, spacing=None):
        """Maximum nearest-surface distance in either direction."""
        return self._surface("HD", y_true, y_pred, average, threshold, spacing)

    def hausdorff_distance_95(self, y_true=None, y_pred=None, *, average="macro", threshold=None, spacing=None):
        """Compute the 95th percentile of pooled directed surface distances."""
        return self._surface("HD95", y_true, y_pred, average, threshold, spacing)

    def average_surface_distance(self, y_true=None, y_pred=None, *, average="macro", threshold=None, spacing=None):
        """Mean directed distance from predicted boundary pixels to the reference boundary."""
        return self._surface("ASD", y_true, y_pred, average, threshold, spacing)

    def average_symmetric_surface_distance(self, y_true=None, y_pred=None, *, average="macro", threshold=None, spacing=None):
        """Mean of all distances after pooling both directions, weighted by boundary size."""
        return self._surface("ASSD", y_true, y_pred, average, threshold, spacing)

    def normalized_surface_dice(self, y_true=None, y_pred=None, tolerance=1.0, *, average="macro", threshold=None, spacing=None):
        """Fraction of boundary sites within tolerance in the two directions combined."""
        return self._surface("NSD", y_true, y_pred, average, threshold, spacing, tolerance)

    def boundary_f1_score(self, y_true=None, y_pred=None, tolerance=1.0, *, average="macro", threshold=None, spacing=None):
        """Harmonic mean of the two directional boundary hit fractions at a given tolerance."""
        return self._surface("BF1", y_true, y_pred, average, threshold, spacing, tolerance)

    PA = pixel_accuracy_score = pixel_accuracy
    FWIOU = frequency_weighted_iou
    DICE = DSC = F1S = dice_coefficient = f1_score = dice_score
    IOU = MIoU = MIOU = JSI = mean_iou = jaccard_index = intersection_over_union
    VOE = volumetric_overlap_error
    PS = precision_score
    RS = sensitivity_score = recall_score
    SS = specificity_score
    FBS = fbeta_score
    TI = tversky_index
    VS = volumetric_similarity
    RVD = relative_volume_difference
    GDS = generalized_dice = generalized_dice_score
    HD = hausdorff_distance
    HD95 = hausdorff_distance_95th_percentile = hausdorff_distance_95
    ASD = average_surface_distance
    ASSD = average_symmetric_surface_distance
    NSD = surface_dice = normalized_surface_dice
    BF1 = boundary_f1_score
