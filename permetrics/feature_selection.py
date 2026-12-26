"""Compare feature subsets to a reference or to repeated selections."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import feature_selection_util as fu
from permetrics.utils.data_util import reduce_rows
from permetrics.utils.multilabel_util import confusion_counts, safe_ratio, score_counts


class FeatureSelectionMetric(Evaluator):
    """Measure recovery of known relevant features and stability across runs.

    Args:
        y_true: Binary reference mask, shared or one per run. Optional for stability and size.
        y_pred: Binary selection vector or matrix with rows for runs and columns for features.
        zero_division: Fallback for undefined recovery ratios, either 0 or 1.
        multi_output: "uniform_average", "raw_values" or relative weights for recovery and size.

    Stability metrics always treat runs equally. Use from_subsets for named features.
    """

    SUPPORT = {
        "PS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FBS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "JSI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FDR": {"type": "min", "range": "[0, 1]", "best": "0"},
        "FPR": {"type": "min", "range": "[0, 1]", "best": "0"},
        "FNR": {"type": "min", "range": "[0, 1]", "best": "0"},
        "HML": {"type": "min", "range": "[0, 1]", "best": "0"},
        "EMR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "NFS": {"type": "unknown", "range": "[0, +inf)", "best": "unknown"},
        "SR": {"type": "unknown", "range": "[0, 1]", "best": "unknown"},
        "NS": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "KI": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "LS": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "JS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "DS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "OS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "HS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PSS": {"type": "max", "range": "[-1, 1]", "best": "1"},
    }

    def __init__(self, y_true=None, y_pred=None, *, zero_division=0, multi_output="uniform_average"):
        super().__init__(y_true, y_pred)
        if not np.isscalar(zero_division) or zero_division not in (0, 1):
            raise ValueError("zero_division must be 0 or 1.")
        self.zero_division = float(zero_division)
        self.multi_output = multi_output
        self.features = None

    @classmethod
    def from_subsets(cls, subsets, *, features, relevant=None, **kwargs):
        """Encode selected feature IDs with a fixed ordered feature universe."""
        target, rows, names = fu.encode_subsets(subsets, features, relevant)
        result = cls(target, rows, **kwargs)
        result.features = names
        return result

    def _rows(self, y_pred):
        return fu.selections(self.y_pred if y_pred is None else y_pred, "y_pred")

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return aligned binary reference and selection matrices for recovery scores."""
        rows = self._rows(y_pred)
        target = fu.selections(self.y_true if y_true is None else y_true, "y_true")
        if target.shape[1] != rows.shape[1] or len(target) not in (1, len(rows)):
            raise ValueError("Provide one reference mask or one matching mask per run.")
        return np.broadcast_to(target, rows.shape), rows

    def selection_frequency(self, y_pred=None):
        """Return the fraction of runs selecting each feature in input column order."""
        return self._rows(y_pred).mean(axis=0)

    def _summary(self, values, multi_output):
        return reduce_rows(values, self.multi_output if multi_output is None else multi_output)

    def _recovery(self, metric, y_true, y_pred, multi_output, beta=1):
        target, rows = self.get_processed_data(y_true, y_pred)
        counts = confusion_counts(target, rows, samplewise=True)
        tp, fp, fn, tn = counts
        if metric == "HML":
            result = (fp + fn) / rows.shape[1]
        elif metric == "EMR":
            result = fp + fn == 0
        elif metric == "FDR":
            result = safe_ratio(fp, tp + fp, self.zero_division)
        elif metric == "FPR":
            result = safe_ratio(fp, fp + tn, self.zero_division)
        elif metric == "FNR":
            result = safe_ratio(fn, tp + fn, self.zero_division)
        else:
            result = score_counts(metric, counts, self.zero_division, beta)
        return self._summary(result, multi_output)

    def precision_score(self, y_true=None, y_pred=None, *, multi_output=None):
        """Fraction of selected features that belong to the relevant set."""
        return self._recovery("PS", y_true, y_pred, multi_output)

    def recall_score(self, y_true=None, y_pred=None, *, multi_output=None):
        """Fraction of relevant features recovered by the selector."""
        return self._recovery("RS", y_true, y_pred, multi_output)

    def f1_score(self, y_true=None, y_pred=None, *, multi_output=None):
        """Harmonic mean of feature recovery precision and recall."""
        return self._recovery("FBS", y_true, y_pred, multi_output)

    def fbeta_score(self, y_true=None, y_pred=None, beta=1.0, *, multi_output=None):
        """Emphasize missed relevant features by choosing beta above one."""
        return self._recovery("FBS", y_true, y_pred, multi_output, beta)

    def jaccard_similarity_index(self, y_true=None, y_pred=None, *, multi_output=None):
        """Intersection over union of the selected and relevant feature sets."""
        return self._recovery("JSI", y_true, y_pred, multi_output)

    def false_discovery_rate(self, y_true=None, y_pred=None, *, multi_output=None):
        """False discovery proportion per run, averaged across runs by default."""
        return self._recovery("FDR", y_true, y_pred, multi_output)

    def false_positive_rate(self, y_true=None, y_pred=None, *, multi_output=None):
        """Fraction of irrelevant features included by the selector."""
        return self._recovery("FPR", y_true, y_pred, multi_output)

    def false_negative_rate(self, y_true=None, y_pred=None, *, multi_output=None):
        """Fraction of relevant features missed by the selector."""
        return self._recovery("FNR", y_true, y_pred, multi_output)

    def hamming_loss(self, y_true=None, y_pred=None, *, multi_output=None):
        """Fraction of feature membership decisions that disagree with the reference."""
        return self._recovery("HML", y_true, y_pred, multi_output)

    def exact_match_ratio(self, y_true=None, y_pred=None, *, multi_output=None):
        """Fraction of runs recovering the entire reference subset exactly."""
        return self._recovery("EMR", y_true, y_pred, multi_output)

    def matthews_correlation_coefficient(self, y_true=None, y_pred=None, *, multi_output=None):
        """Correlation between selected and relevant feature membership."""
        return self._recovery("MCC", y_true, y_pred, multi_output)

    def number_of_selected_features(self, y_pred=None, *, multi_output=None):
        """Number of features selected per run, averaged by default."""
        return self._summary(self._rows(y_pred).sum(axis=1), multi_output)

    def selection_ratio(self, y_pred=None, *, multi_output=None):
        """Share of the full candidate universe retained per run."""
        return self._summary(self._rows(y_pred).mean(axis=1), multi_output)

    def nogueira_stability(self, y_pred=None):
        """Correct the mean sample variance of feature inclusion for chance selection."""
        return fu.stability(self._rows(y_pred), "NS")

    def kuncheva_index(self, y_pred=None):
        """Measure chance-corrected overlap for equal-size selections with k features."""
        return fu.stability(self._rows(y_pred), "KI")

    def lustgarten_stability(self, y_pred=None):
        """Normalize excess overlap by the feasible overlap range for each pair."""
        return fu.stability(self._rows(y_pred), "LS")

    def jaccard_stability(self, y_pred=None):
        """Average the intersection over union of selected subsets over distinct run pairs."""
        return fu.stability(self._rows(y_pred), "JS")

    def dice_stability(self, y_pred=None):
        """Average pairwise Dice similarity between selected feature sets."""
        return fu.stability(self._rows(y_pred), "DS")

    def ochiai_stability(self, y_pred=None):
        """Average cosine similarity between binary selection vectors."""
        return fu.stability(self._rows(y_pred), "OS")

    def hamming_stability(self, y_pred=None):
        """Average the fraction of features whose membership agrees across two runs."""
        return fu.stability(self._rows(y_pred), "HS")

    def pearson_stability(self, y_pred=None):
        """Average the Pearson correlation between pairs of selection indicators."""
        return fu.stability(self._rows(y_pred), "PSS")

    PS = precision_score
    RS = recall_score
    F1S = F1 = f1_score
    FBS = fbeta_score
    JSI = jaccard_score = jaccard_similarity_index
    FDR = false_discovery_rate
    FPR = false_positive_rate
    FNR = false_negative_rate
    HML = hamming_loss
    EMR = exact_match_ratio
    MCC = matthews_correlation_coefficient
    NFS = number_of_selected_features
    SR = selection_ratio
    NS = nogueira_index = nogueira_stability
    KI = kuncheva_stability = kuncheva_index
    LS = lustgarten_index = lustgarten_stability
    JS = jaccard_stability
    DS = dice_stability
    OS = ochiai_stability
    HS = hamming_stability
    PSS = pearson_correlation_stability = pearson_stability
