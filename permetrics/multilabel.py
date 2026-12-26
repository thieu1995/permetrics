"""Evaluate predictions where each sample can have several labels."""

import numpy as np
from scipy import sparse

from permetrics.evaluator import Evaluator
from permetrics.ranking import RankingMetric
from permetrics.utils import multilabel_util as mu


class MultiLabelMetric(Evaluator):
    """Evaluate label sets, independent binary predictions and within-sample rankings.

    Args:
        y_true: Binary matrix of shape (n_samples, n_labels) or collections of label IDs.
        y_pred: Matching indicators, probabilities, decision scores or collections of IDs.
        labels: Names in matrix column order, or the complete vocabulary for ID input.
        input_format: "indicator" (default) or "labels" for a collection per sample.
        threshold: Inclusive decision threshold, scalar or one value per column.
        zero_division: Score for an undefined ratio, either 0 (default) or 1.

    Decision metrics accept dense arrays, binary SciPy sparse matrices or label
    collections. Score-based measures use dense aligned matrices without thresholding.
    For label-based measures choose "macro", "weighted", "micro", "samples" or
    None for a dictionary. Sample-based measures accept multi_output="raw_values".
    """

    SUPPORT = {
        "AS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ZOL": {"type": "min", "range": "[0, 1]", "best": "0"},
        "HML": {"type": "min", "range": "[0, 1]", "best": "0"},
        "HAS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F2S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FBS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "JSI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "SS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NPV": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BAS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "GMS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "CKS": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "LRAP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "LRL": {"type": "min", "range": "[0, 1]", "best": "0"},
        "CE": {"type": "min", "range": "[0, +inf)", "best": "unknown"},
        "OE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "P": {"type": "max", "range": "[0, 1]", "best": "1"},
        "R": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NDCG": {"type": "max", "range": "[0, 1]", "best": "1"},
        "APS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BCE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "BSL": {"type": "min", "range": "[0, 1]", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, *, labels=None, input_format="indicator", threshold=0.5, zero_division=0):
        super().__init__(y_true, y_pred)
        self.labels = labels
        self.input_format = input_format
        self.threshold = threshold
        self.zero_division = zero_division

    @classmethod
    def get_support(cls, name=None, verbose=True):
        """Return the optimization direction, range and best value for a short name or 'all'."""
        if name != "all" and name not in cls.SUPPORT:
            raise ValueError(f"MultiLabelMetric doesn't support metric named: {name}")
        selected = cls.SUPPORT if name == "all" else {name: cls.SUPPORT[name]}
        if verbose:
            for key, value in selected.items():
                print(f"Metric {key}: {value}")
        return selected if name == "all" else selected[name]

    def get_processed_data(self, y_true=None, y_pred=None, labels=None):
        """Return binary targets, unthresholded predictions and label names."""
        target = self.y_true if y_true is None else y_true
        prediction = self.y_pred if y_pred is None else y_pred
        names = self.labels if labels is None else labels
        return mu.format_multilabel_data(target, prediction, names, self.input_format)

    def _decisions(self, y_true, y_pred, labels, threshold, sample_weight):
        target, scores, names = self.get_processed_data(y_true, y_pred, labels)
        decisions = mu.decisions(scores, self.threshold if threshold is None else threshold)
        return target, decisions, names, mu.sample_weights(sample_weight, target.shape[0])

    def _scores(self, y_true, y_pred, labels, sample_weight):
        target, scores, names = self.get_processed_data(y_true, y_pred, labels)
        if sparse.issparse(target) or sparse.issparse(scores):
            raise ValueError("This metric requires dense indicator targets and a dense score matrix.")
        weights = mu.sample_weights(sample_weight, len(target))
        return target, scores, names, None if weights is None else weights / weights.max()

    def _fallback(self, zero_division):
        value = self.zero_division if zero_division is None else zero_division
        if not np.isscalar(value) or value not in (0, 1):
            raise ValueError("zero_division must be 0 or 1.")
        return float(value)

    def multilabel_confusion_matrix(self, y_true=None, y_pred=None, samplewise=False, labels=None, threshold=None, sample_weight=None):
        """Return [[TN, FP], [FN, TP]] for each label or, with samplewise=True, each sample."""
        target, predicted, _, weights = self._decisions(y_true, y_pred, labels, threshold, sample_weight)
        tp, fp, fn, tn = mu.confusion_counts(target, predicted, samplewise, weights)
        return np.stack((tn, fp, fn, tp), axis=1).reshape(-1, 2, 2)

    def _set_metric(self, metric, y_true, y_pred, *, labels=None, threshold=None, sample_weight=None, multi_output="uniform_average", normalize=True):
        target, predicted, _, weights = self._decisions(y_true, y_pred, labels, threshold, sample_weight)
        _, fp, fn, _ = mu.confusion_counts(target, predicted, samplewise=True)
        errors = fp + fn
        if metric in ("AS", "ZOL"):
            values = errors == 0 if metric == "AS" else errors > 0
            if not normalize:
                if multi_output == "raw_values":
                    raise ValueError("normalize=False requires a single aggregate.")
                return int(values.sum()) if weights is None else float(weights @ values)
        else:
            values = errors / target.shape[1]
            if metric == "HAS":
                values = 1 - values
        return mu.reduce_samples(values, weights, multi_output)

    def subset_accuracy_score(self, y_true=None, y_pred=None, normalize=True, **kwargs):
        """Fraction of exact matches, or their count if normalize=False."""
        return self._set_metric("AS", y_true, y_pred, normalize=normalize, **kwargs)

    def zero_one_loss(self, y_true=None, y_pred=None, normalize=True, **kwargs):
        """Fraction of samples with an incorrect label set, or their count if normalize=False."""
        return self._set_metric("ZOL", y_true, y_pred, normalize=normalize, **kwargs)

    def hamming_loss(self, y_true=None, y_pred=None, **kwargs):
        """Mean fraction of incorrect label decisions per sample."""
        return self._set_metric("HML", y_true, y_pred, **kwargs)

    def hamming_accuracy_score(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of correct label decisions, including correctly absent labels."""
        return self._set_metric("HAS", y_true, y_pred, **kwargs)

    def _aggregate(self, metric, y_true, y_pred, average, *, labels=None, threshold=None, sample_weight=None, zero_division=None, beta=1.0):
        target, predicted, names, weights = self._decisions(y_true, y_pred, labels, threshold, sample_weight)
        fallback = self._fallback(zero_division)
        samplewise = average == "samples"
        if weights is not None:
            weights = weights / weights.max()
        counts = mu.confusion_counts(target, predicted, samplewise, None if samplewise else weights)
        if average == "micro":
            pooled = [count.sum() for count in counts]
            return float(mu.score_counts(metric, pooled, fallback, beta))
        values = mu.score_counts(metric, counts, fallback, beta)
        return mu.reduce_values(values, average, names, counts[0] + counts[2], weights, fallback)

    def precision_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Precision among predicted positives."""
        return self._aggregate("PS", y_true, y_pred, average, **kwargs)

    def recall_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Recall among true positives and missed positives."""
        return self._aggregate("RS", y_true, y_pred, average, **kwargs)

    def f1_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Harmonic mean of precision and recall before averaging."""
        return self._aggregate("FBS", y_true, y_pred, average, beta=1.0, **kwargs)

    def f2_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """F-beta score with beta=2, emphasizing recall."""
        return self._aggregate("FBS", y_true, y_pred, average, beta=2.0, **kwargs)

    def fbeta_score(self, y_true=None, y_pred=None, beta=1.0, average="macro", **kwargs):
        """F-beta score with finite beta >= 0. Beta zero gives precision."""
        return self._aggregate("FBS", y_true, y_pred, average, beta=beta, **kwargs)

    def jaccard_similarity_index(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Intersection over union. Use average='samples' for example-based Jaccard."""
        return self._aggregate("JSI", y_true, y_pred, average, **kwargs)

    def specificity_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Recall of the negative class."""
        return self._aggregate("SS", y_true, y_pred, average, **kwargs)

    def negative_predictive_value(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Fraction of negative predictions that are correct."""
        return self._aggregate("NPV", y_true, y_pred, average, **kwargs)

    def balanced_accuracy_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Arithmetic mean of recall and specificity for each binary task."""
        return self._aggregate("BAS", y_true, y_pred, average, **kwargs)

    def g_mean_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Geometric mean of recall and specificity for each binary task."""
        return self._aggregate("GMS", y_true, y_pred, average, **kwargs)

    def matthews_correlation_coefficient(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Matthews correlation of binary label decisions."""
        return self._aggregate("MCC", y_true, y_pred, average, **kwargs)

    def cohen_kappa_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """Cohen's chance-corrected agreement for binary label decisions."""
        return self._aggregate("CKS", y_true, y_pred, average, **kwargs)

    def _ranking(self, calculate, y_true, y_pred, *, labels=None, sample_weight=None, multi_output="uniform_average"):
        target, scores, _, weights = self._scores(y_true, y_pred, labels, sample_weight)
        values = [calculate(y, s) for y, s in zip(target, scores)]
        return mu.reduce_samples(values, weights, multi_output)

    def label_ranking_average_precision_score(self, y_true=None, y_pred=None, **kwargs):
        """Mean precision at relevant labels, grouping score ties. Empty targets score 1."""
        return self._ranking(mu.label_ranking_average_precision, y_true, y_pred, **kwargs)

    def label_ranking_loss(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of relevant/irrelevant pairs in the wrong order, counting ties as errors."""
        return self._ranking(mu.ranking_loss, y_true, y_pred, **kwargs)

    def coverage_error(self, y_true=None, y_pred=None, **kwargs):
        """Depth needed to cover all positives, including ties. Empty targets score 0."""
        return self._ranking(mu.coverage_error, y_true, y_pred, **kwargs)

    def one_error(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of samples whose top-scoring label is irrelevant. The first column wins ties."""
        return self._ranking(lambda y, s: not y[np.argmax(s)], y_true, y_pred, **kwargs)

    def _top_k(self, metric, y_true, y_pred, k, *, labels=None, sample_weight=None, multi_output="uniform_average"):
        target, scores, _, weights = self._scores(y_true, y_pred, labels, sample_weight)
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= target.shape[1]:
            raise ValueError("k must be an integer between 1 and the number of labels.")
        ranking = RankingMetric(target, scores, multi_output="raw_values")
        values = getattr(ranking, metric)(k=k)
        return mu.reduce_samples(values, weights, multi_output)

    def precision_at_k(self, y_true=None, y_pred=None, k=1, **kwargs):
        """Fraction of the k highest-scoring labels that are relevant, in stable order."""
        return self._top_k("P", y_true, y_pred, k, **kwargs)

    def recall_at_k(self, y_true=None, y_pred=None, k=1, **kwargs):
        """Fraction of true labels covered by the first k predictions. Empty targets score 0."""
        return self._top_k("R", y_true, y_pred, k, **kwargs)

    def normalized_discounted_cumulative_gain(self, y_true=None, y_pred=None, k=1, **kwargs):
        """Binary nDCG at k, with gains averaged over ties and zero for empty targets."""
        return self._top_k("NDCG", y_true, y_pred, k, **kwargs)

    def average_precision_score(self, y_true=None, y_pred=None, average="macro", *, labels=None, sample_weight=None, zero_division=None):
        """Non-interpolated average precision. Labels without positives use zero_division."""
        target, scores, names, weights = self._scores(y_true, y_pred, labels, sample_weight)
        return mu.curve_scores(target, scores, names, "APS", average, weights, self._fallback(zero_division))

    def roc_auc_score(self, y_true=None, y_pred=None, average="macro", *, labels=None, sample_weight=None, zero_division=None):
        """Binary ROC AUC with half credit for ties. One-class groups use zero_division."""
        target, scores, names, weights = self._scores(y_true, y_pred, labels, sample_weight)
        return mu.curve_scores(target, scores, names, "AUC", average, weights, self._fallback(zero_division))

    def binary_cross_entropy(self, y_true=None, y_pred=None, *, labels=None, sample_weight=None, multi_output="uniform_average"):
        """Mean negative log probability of independent binary outcomes, in nats."""
        target, scores, _, weights = self._scores(y_true, y_pred, labels, sample_weight)
        return mu.reduce_samples(mu.probability_loss(target, scores, "BCE"), weights, multi_output)

    def brier_score_loss(self, y_true=None, y_pred=None, *, labels=None, sample_weight=None, multi_output="uniform_average"):
        """Mean squared probability error over independent label decisions."""
        target, scores, _, weights = self._scores(y_true, y_pred, labels, sample_weight)
        return mu.reduce_samples(mu.probability_loss(target, scores, "BSL"), weights, multi_output)

    CM = confusion_matrix = multilabel_confusion_matrix
    AS = SAS = EMR = accuracy_score = exact_match_ratio = subset_accuracy = subset_accuracy_score
    ZOL = zero_one_loss
    HML = hamming_loss
    HAS = hamming_accuracy = hamming_accuracy_score
    PS = precision_score
    RS = recall_score
    F1S = f1_score
    F2S = f2_score
    FBS = fbeta_score
    JSI = JSS = jaccard_score = jaccard_similarity_score = jaccard_similarity_index
    SS = specificity_score
    NPV = negative_predictive_value
    BAS = balanced_accuracy_score
    GMS = g_mean_score
    MCC = matthews_correlation_coefficient
    CKS = cohen_kappa_score
    LRAP = label_ranking_average_precision = label_ranking_average_precision_score
    LRL = label_ranking_loss
    CE = coverage_error
    OE = one_error
    P = precision_at_k
    R = recall_at_k
    NDCG = ndcg_at_k = normalized_discounted_cumulative_gain
    APS = average_precision_score
    AUC = ROC = RAS = roc_auc_score
    BCE = CEL = crossentropy_loss = binary_cross_entropy_loss = binary_cross_entropy
    BSL = brier_score_loss
