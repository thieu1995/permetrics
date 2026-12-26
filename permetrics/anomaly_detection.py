"""Anomaly scores, budgeted alerts and time series event evaluation."""

from functools import partial

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import anomaly_detection_util as au
from permetrics.utils.multilabel_util import confusion_counts


class AnomalyDetectionMetric(Evaluator):
    """Evaluate one detector stream or a panel of independent anomaly series.

    Args:
        y_true: Binary labels with 1 for anomalies and 0 for normal samples.
        y_pred: Binary alerts or real-valued anomaly scores aligned with y_true.
        threshold: Inclusive alert cutoff, scalar or one value per column.
        higher_is_anomaly: Set False when smaller scores indicate anomalies.
        zero_division: Value for undefined ratios, either 0 (default) or 1.
        multi_output: "raw_values" (default), "uniform_average" or relative series weights.

    Use shape (n_samples,) or (n_samples, n_series). Each column has its own
    thresholds, ranks and contiguous events. Curve and top-k scores use the
    original scores. Point, event, range and adjusted decisions use threshold.
    All scalar metrics accept multi_output and zero_division overrides.
    """

    SUPPORT = {
        "AS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FBS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "SS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FPR": {"type": "min", "range": "[0, 1]", "best": "0"},
        "FNR": {"type": "min", "range": "[0, 1]", "best": "0"},
        "BAS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "GMS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "JSI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PAUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "APS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PRAUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BF1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PAK": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RAK": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1K": {"type": "max", "range": "[0, 1]", "best": "1"},
        "LIFT": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "EP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ER": {"type": "max", "range": "[0, 1]", "best": "1"},
        "EF1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "CF1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MTTD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RF1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RFBS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PAP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PAR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PAF1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AUPAF1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RAUCROC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RAUCPR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "VUSROC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "VUSPR": {"type": "max", "range": "[0, 1]", "best": "1"},
    }

    def __init__(self, y_true=None, y_pred=None, *, threshold=0.5, higher_is_anomaly=True,
                 zero_division=0, multi_output="raw_values"):
        super().__init__(y_true, y_pred)
        if not isinstance(higher_is_anomaly, (bool, np.bool_)):
            raise ValueError("higher_is_anomaly must be boolean.")
        self.threshold = threshold
        self.higher_is_anomaly = higher_is_anomaly
        self.zero_division = zero_division
        self.multi_output = multi_output

    @classmethod
    def get_support(cls, name=None, verbose=True):
        """Return the optimization direction, range and best value for a short name or 'all'."""
        if name != "all" and name not in cls.SUPPORT:
            raise ValueError(f"AnomalyDetectionMetric doesn't support metric named: {name}")
        selected = cls.SUPPORT if name == "all" else {name: cls.SUPPORT[name]}
        if verbose:
            for key, value in selected.items():
                print(f"Metric {key}: {value}")
        return selected if name == "all" else selected[name]

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return aligned 2D boolean targets and unthresholded scores."""
        target = self.y_true if y_true is None else y_true
        scores = self.y_pred if y_pred is None else y_pred
        return au.format_anomaly_data(target, scores)

    def _decisions(self, y_true, y_pred, threshold):
        target, scores = self.get_processed_data(y_true, y_pred)
        cutoff = self.threshold if threshold is None else threshold
        return target, au.decisions(scores, cutoff, self.higher_is_anomaly)

    def _aggregate(self, func, target, predictions, *, multi_output=None, zero_division=None):
        fallback = self.zero_division if zero_division is None else zero_division
        if not np.isscalar(fallback) or fallback not in (0, 1):
            raise ValueError("zero_division must be 0 or 1.")
        values = [func(y, p, fallback=float(fallback)) for y, p in zip(target.T, predictions.T)]
        return au.reduce_series(values, self.multi_output if multi_output is None else multi_output)

    def _binary(self, func, y_true, y_pred, *, threshold=None, **kwargs):
        return self._aggregate(func, *self._decisions(y_true, y_pred, threshold), **kwargs)

    def _scores(self, func, y_true, y_pred, **kwargs):
        operation = partial(func, higher_is_anomaly=self.higher_is_anomaly)
        return self._aggregate(operation, *self.get_processed_data(y_true, y_pred), **kwargs)

    def confusion_matrix(self, y_true=None, y_pred=None, *, threshold=None):
        """Return [[TN, FP], [FN, TP]] for a single series, or one matrix per column."""
        target, decisions = self._decisions(y_true, y_pred, threshold)
        tp, fp, fn, tn = confusion_counts(target, decisions)
        matrices = np.stack((tn, fp, fn, tp), axis=1).reshape(-1, 2, 2)
        return matrices[0] if len(matrices) == 1 else matrices

    def best_f1_threshold(self, y_true=None, y_pred=None):
        """Strictest observed threshold attaining the best point F1, separately per series."""
        target, scores = self.get_processed_data(y_true, y_pred)
        thresholds = [au.curve_score(y, s, "threshold", self.higher_is_anomaly, 0) for y, s in zip(target.T, scores.T)]
        return thresholds[0].item() if len(thresholds) == 1 else np.asarray(thresholds)

    def accuracy_score(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of correct normal and anomaly decisions."""
        return self._binary(partial(au.point_score, metric="AS"), y_true, y_pred, **kwargs)

    def precision_score(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of alerts that are true anomalies."""
        return self._binary(partial(au.point_score, metric="PS"), y_true, y_pred, **kwargs)

    def recall_score(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of anomalous samples flagged by the detector."""
        return self._binary(partial(au.point_score, metric="RS"), y_true, y_pred, **kwargs)

    def f1_score(self, y_true=None, y_pred=None, **kwargs):
        """Harmonic mean of point precision and recall."""
        return self._binary(partial(au.point_score, metric="FBS"), y_true, y_pred, **kwargs)

    def fbeta_score(self, y_true=None, y_pred=None, beta=1.0, **kwargs):
        """Point F-beta. Larger beta gives more weight to recall."""
        return self._binary(partial(au.point_score, metric="FBS", beta=beta), y_true, y_pred, **kwargs)

    def specificity_score(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of normal samples that did not raise an alert."""
        return self._binary(partial(au.point_score, metric="SS"), y_true, y_pred, **kwargs)

    def false_positive_rate(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of normal samples flagged as anomalous."""
        return self._binary(partial(au.point_score, metric="FPR"), y_true, y_pred, **kwargs)

    def false_negative_rate(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of anomalous samples missed."""
        return self._binary(partial(au.point_score, metric="FNR"), y_true, y_pred, **kwargs)

    def balanced_accuracy_score(self, y_true=None, y_pred=None, **kwargs):
        """Arithmetic mean of sensitivity and specificity."""
        return self._binary(partial(au.point_score, metric="BAS"), y_true, y_pred, **kwargs)

    def g_mean_score(self, y_true=None, y_pred=None, **kwargs):
        """Geometric mean of sensitivity and specificity."""
        return self._binary(partial(au.point_score, metric="GMS"), y_true, y_pred, **kwargs)

    def matthews_correlation_coefficient(self, y_true=None, y_pred=None, **kwargs):
        """Correlation between the binary targets and alert decisions."""
        return self._binary(partial(au.point_score, metric="MCC"), y_true, y_pred, **kwargs)

    def jaccard_similarity_index(self, y_true=None, y_pred=None, **kwargs):
        """Intersection over union of detected and true anomaly points."""
        return self._binary(partial(au.point_score, metric="JSI"), y_true, y_pred, **kwargs)

    def roc_auc_score(self, y_true=None, y_pred=None, **kwargs):
        """ROC area over all distinct scores. Tied anomaly and normal scores receive half credit."""
        return self._scores(partial(au.curve_score, metric="AUC"), y_true, y_pred, **kwargs)

    def partial_roc_auc_score(self, y_true=None, y_pred=None, max_fpr=0.1, **kwargs):
        """McClish-standardized ROC area up to max_fpr in (0, 1]."""
        return self._scores(partial(au.curve_score, metric="PAUC", max_fpr=max_fpr), y_true, y_pred, **kwargs)

    def average_precision_score(self, y_true=None, y_pred=None, **kwargs):
        """Non-interpolated precision weighted by successive increases in recall."""
        return self._scores(partial(au.curve_score, metric="APS"), y_true, y_pred, **kwargs)

    def pr_auc_score(self, y_true=None, y_pred=None, **kwargs):
        """Trapezoidal area of the precision-recall curve starting at recall 0, precision 1."""
        return self._scores(partial(au.curve_score, metric="PRAUC"), y_true, y_pred, **kwargs)

    def best_f1_score(self, y_true=None, y_pred=None, **kwargs):
        """Maximum point F1 over all observed thresholds. Select thresholds on validation data."""
        return self._scores(partial(au.curve_score, metric="BF1"), y_true, y_pred, **kwargs)

    def precision_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Precision for exactly k alerts. Default k is the number of anomalies."""
        return self._scores(partial(au.budget_score, metric="PAK", k=k), y_true, y_pred, **kwargs)

    def recall_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Recall for the k most anomalous samples, with input order breaking ties."""
        return self._scores(partial(au.budget_score, metric="RAK", k=k), y_true, y_pred, **kwargs)

    def f1_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Point F1 for a fixed budget of k alerts."""
        return self._scores(partial(au.budget_score, metric="F1K", k=k), y_true, y_pred, **kwargs)

    def lift_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Top-k precision divided by anomaly prevalence."""
        return self._scores(partial(au.budget_score, metric="LIFT", k=k), y_true, y_pred, **kwargs)

    def event_precision(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of predicted runs intersecting at least one true event."""
        return self._binary(partial(au.event_score, metric="EP"), y_true, y_pred, **kwargs)

    def event_recall(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of true events with at least one alert."""
        return self._binary(partial(au.event_score, metric="ER"), y_true, y_pred, **kwargs)

    def event_f1_score(self, y_true=None, y_pred=None, **kwargs):
        """Harmonic mean of event precision and event recall, allowing many-to-many overlap."""
        return self._binary(partial(au.event_score, metric="EF1"), y_true, y_pred, **kwargs)

    def composite_f1_score(self, y_true=None, y_pred=None, **kwargs):
        """Harmonic mean of point precision and event recall."""
        return self._binary(partial(au.event_score, metric="CF1"), y_true, y_pred, **kwargs)

    def mean_time_to_detect(self, y_true=None, y_pred=None, **kwargs):
        """Mean delay in samples to the first in-event alert, or infinity if no event was detected."""
        return self._binary(partial(au.event_score, metric="MTTD"), y_true, y_pred, **kwargs)

    def range_precision(self, y_true=None, y_pred=None, *, alpha=0.0, bias="flat", cardinality="reciprocal", **kwargs):
        """Mean position-weighted coverage of predicted runs by true events."""
        def precision(target, predicted, fallback):
            return au.range_overlap(predicted, target, fallback, alpha, bias, cardinality)

        return self._binary(precision, y_true, y_pred, **kwargs)

    def range_recall(self, y_true=None, y_pred=None, *, alpha=0.0, bias="flat", cardinality="reciprocal", **kwargs):
        """Mean position-weighted coverage of true events by predicted runs."""
        return self._binary(partial(au.range_overlap, alpha=alpha, bias=bias, cardinality=cardinality), y_true, y_pred, **kwargs)

    def range_f1_score(self, y_true=None, y_pred=None, *, alpha=0.0, bias="flat", cardinality="reciprocal",
                       precision_alpha=0.0, precision_bias="flat", **kwargs):
        """Harmonic mean of range precision and recall. Alpha and bias apply to recall."""
        score = partial(au.range_fscore, beta=1, alpha=alpha, bias=bias, cardinality=cardinality,
                        precision_alpha=precision_alpha, precision_bias=precision_bias)
        return self._binary(score, y_true, y_pred, **kwargs)

    def range_fbeta_score(self, y_true=None, y_pred=None, beta=1.0, *, alpha=0.0, bias="flat", cardinality="reciprocal",
                          precision_alpha=0.0, precision_bias="flat", **kwargs):
        """Weighted harmonic mean of range scores. Set precision_alpha and precision_bias separately."""
        score = partial(au.range_fscore, beta=beta, alpha=alpha, bias=bias, cardinality=cardinality,
                        precision_alpha=precision_alpha, precision_bias=precision_bias)
        return self._binary(score, y_true, y_pred, **kwargs)

    def point_adjusted_precision(self, y_true=None, y_pred=None, k=0, **kwargs):
        """Point precision after filling events with strictly more than k percent coverage."""
        return self._binary(partial(au.adjusted_score, metric="PAP", k=k), y_true, y_pred, **kwargs)

    def point_adjusted_recall(self, y_true=None, y_pred=None, k=0, **kwargs):
        """Point recall under PA%K. Set k=100 to disable adjustment."""
        return self._binary(partial(au.adjusted_score, metric="PAR", k=k), y_true, y_pred, **kwargs)

    def point_adjusted_f1_score(self, y_true=None, y_pred=None, k=0, **kwargs):
        """F1 under PA%K. The default k=0 fills an event after any hit."""
        return self._binary(partial(au.adjusted_score, metric="PAF1", k=k), y_true, y_pred, **kwargs)

    def point_adjusted_f1_auc(self, y_true=None, y_pred=None, **kwargs):
        """Exact mean F1 over percentage cutoffs k from 0 to 100."""
        return self._binary(partial(au.adjusted_score, metric="AUPAF1"), y_true, y_pred, **kwargs)

    def range_roc_auc(self, y_true=None, y_pred=None, buffer_size=None, **kwargs):
        """Range-aware ROC area at one buffer width. Default width is the median event length rounded down."""
        return self._scores(partial(au.buffered_score, metric="RAUCROC", size=buffer_size), y_true, y_pred, **kwargs)

    def range_pr_auc(self, y_true=None, y_pred=None, buffer_size=None, **kwargs):
        """Range-aware PR area at one buffer width. Each side extends by buffer_size // 2 samples."""
        return self._scores(partial(au.buffered_score, metric="RAUCPR", size=buffer_size), y_true, y_pred, **kwargs)

    def vus_roc(self, y_true=None, y_pred=None, max_buffer_size=None, **kwargs):
        """Mean range ROC area over integer widths from zero through max_buffer_size."""
        return self._scores(partial(au.buffered_score, metric="VUSROC", size=max_buffer_size), y_true, y_pred, **kwargs)

    def vus_pr(self, y_true=None, y_pred=None, max_buffer_size=None, **kwargs):
        """Mean range PR area over integer widths from zero through max_buffer_size."""
        return self._scores(partial(au.buffered_score, metric="VUSPR", size=max_buffer_size), y_true, y_pred, **kwargs)

    CM = confusion_matrix
    AS = accuracy_score
    PS = precision = precision_score
    RS = recall = recall_score
    F1S = F1 = f1_score
    FBS = fbeta_score
    SS = TNR = specificity_score
    FPR = false_positive_rate
    FNR = false_negative_rate
    BAS = balanced_accuracy_score
    GMS = g_mean_score
    MCC = matthews_correlation_coefficient
    JSI = jaccard_similarity_index
    AUC = AUROC = ROC = roc_auc_score
    PAUC = partial_auc = partial_roc_auc_score
    APS = AP = average_precision_score
    PRAUC = AUPRC = precision_recall_auc = pr_auc_score
    BF1 = max_f1_score = best_f1_score
    PAK = precision_at_k
    RAK = recall_at_k
    F1K = f1_at_k
    LIFT = lift_score = lift_at_k
    EP = event_precision
    ER = event_recall
    EF1 = event_f1_score
    CF1 = FC1 = composite_f1_score
    MTTD = mean_detection_delay = mean_time_to_detect
    RP = range_precision
    RR = range_recall
    RF1 = range_f1_score
    RFBS = range_fbeta_score
    PAP = point_adjusted_precision
    PAR = point_adjusted_recall
    PAF1 = point_adjusted_f1_score
    AUPAF1 = point_adjusted_f1_auc
    RAUCROC = R_AUC_ROC = range_roc_auc
    RAUCPR = R_AUC_PR = range_pr_auc
    VUSROC = VUS_ROC = vus_roc
    VUSPR = VUS_PR = vus_pr
