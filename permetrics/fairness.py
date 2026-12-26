"""Between-group differences and ratios for binary decisions."""

import numpy as np
from scipy.special import xlogy

from permetrics.evaluator import Evaluator
from permetrics.utils import fairness_util as fu


class FairnessMetric(Evaluator):
    """Compare rates across observed groups, with equal treatment of groups in the extrema.

    Args:
        y_true: Binary ground truth, optional for demographic parity.
        y_pred: Binary decisions or probabilities of class one.
        sensitive_features: Group labels or one row of attributes per observation.
        threshold: Predict class one when the probability reaches this cutoff.
        sample_weight: Optional nonnegative observation weights.
        zero_division: Value for undefined group rates, NaN by default.
    """

    SUPPORT = {
        "DPD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "DPR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "EOD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "EOR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FPRD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "FPRR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PPD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "PPR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ACCD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "ACCR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ERRD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "ERRR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NPVD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "NPVR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "EODDS": {"type": "min", "range": "[0, 1]", "best": "0"},
        "EORATIO": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AAOD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "TI": {"type": "min", "range": "[0, +inf)", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, sensitive_features=None, *, threshold=0.5, sample_weight=None, zero_division=np.nan):
        super().__init__(y_true, y_pred)
        self.sensitive_features = sensitive_features
        self.threshold = threshold
        self.sample_weight = sample_weight
        self.zero_division = zero_division

    def get_processed_data(self, y_true=None, y_pred=None, threshold=None):
        """Return binary ground truth, decisions and sample weights."""
        return fu.decisions(self.y_true if y_true is None else y_true, self.y_pred if y_pred is None else y_pred,
                            self.threshold if threshold is None else threshold, self.sample_weight)

    def _rates(self, y_true, y_pred, sensitive_features, threshold):
        groups = self.sensitive_features if sensitive_features is None else sensitive_features
        return fu.rates(*self.get_processed_data(y_true, y_pred, threshold), groups, self.zero_division)

    def group_metrics(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Return group weights and available rates by original label or intersection tuple."""
        names, rates = self._rates(y_true, y_pred, sensitive_features, threshold)
        return {name: {key: float(values[i]) for key, values in rates.items()} for i, name in enumerate(names)}

    def _score(self, rate, ratio, y_true, y_pred, sensitive_features, threshold):
        _, data = self._rates(y_true, y_pred, sensitive_features, threshold)
        if rate != "SR" and "TPR" not in data:
            raise ValueError("This metric requires y_true.")
        if rate in data:
            return fu.disparity(data[rate], ratio)
        gaps = [fu.disparity(data[key], ratio) for key in ("TPR", "FPR")]
        if rate == "AAOD":
            return float(np.mean(gaps))
        return float(np.min(gaps) if ratio else np.max(gaps))

    def demographic_parity_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Largest absolute difference between selection rates."""
        return self._score("SR", False, y_true, y_pred, sensitive_features, threshold)

    def demographic_parity_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Ratio of the smallest to the largest of the selection rates."""
        return self._score("SR", True, y_true, y_pred, sensitive_features, threshold)

    def equal_opportunity_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Largest absolute difference between true positive rates."""
        return self._score("TPR", False, y_true, y_pred, sensitive_features, threshold)

    def equal_opportunity_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Ratio of the smallest to the largest of the true positive rates."""
        return self._score("TPR", True, y_true, y_pred, sensitive_features, threshold)

    def false_positive_rate_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Largest absolute difference between false positive rates."""
        return self._score("FPR", False, y_true, y_pred, sensitive_features, threshold)

    def false_positive_rate_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Ratio of the smallest to the largest of the false positive rates."""
        return self._score("FPR", True, y_true, y_pred, sensitive_features, threshold)

    def predictive_parity_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Largest absolute difference between positive predictive values."""
        return self._score("PPV", False, y_true, y_pred, sensitive_features, threshold)

    def predictive_parity_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Ratio of the smallest to the largest of the positive predictive values."""
        return self._score("PPV", True, y_true, y_pred, sensitive_features, threshold)

    def accuracy_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Largest absolute difference between group accuracies."""
        return self._score("ACC", False, y_true, y_pred, sensitive_features, threshold)

    def accuracy_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Ratio of the smallest to the largest of the group accuracies."""
        return self._score("ACC", True, y_true, y_pred, sensitive_features, threshold)

    def error_rate_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Largest absolute difference between misclassification rates."""
        return self._score("ERR", False, y_true, y_pred, sensitive_features, threshold)

    def error_rate_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Ratio of the smallest to the largest of the misclassification rates."""
        return self._score("ERR", True, y_true, y_pred, sensitive_features, threshold)

    def negative_predictive_value_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Largest absolute difference between negative predictive values."""
        return self._score("NPV", False, y_true, y_pred, sensitive_features, threshold)

    def negative_predictive_value_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Ratio of the smallest to the largest of the negative predictive values."""
        return self._score("NPV", True, y_true, y_pred, sensitive_features, threshold)

    def equalized_odds_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Worst of the true and false positive rate differences."""
        return self._score("EODDS", False, y_true, y_pred, sensitive_features, threshold)

    def equalized_odds_ratio(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Smaller of the true and false positive rate ratios."""
        return self._score("EORATIO", True, y_true, y_pred, sensitive_features, threshold)

    def average_absolute_odds_difference(self, y_true=None, y_pred=None, sensitive_features=None, threshold=None):
        """Mean of the true and false positive rate gaps."""
        return self._score("AAOD", False, y_true, y_pred, sensitive_features, threshold)

    def theil_index(self, y_true=None, y_pred=None, threshold=None):
        """Individual benefit inequality relative to the weighted mean benefit."""
        truth, pred, weights = self.get_processed_data(y_true, y_pred, threshold)
        if truth is None:
            raise ValueError("Theil index requires y_true.")
        benefit = 1.0 + pred - truth
        mean = np.average(benefit, weights=weights)
        if mean == 0:
            raise ValueError("Theil index requires a positive mean benefit.")
        z = benefit / mean
        return float(np.average(xlogy(z, z), weights=weights))

    DPD = demographic_parity_difference
    DPR = demographic_parity_ratio
    EOD = TPRD = equal_opportunity_difference
    EOR = TPRR = equal_opportunity_ratio
    FPRD = false_positive_rate_difference
    FPRR = false_positive_rate_ratio
    PPD = predictive_parity_difference
    PPR = predictive_parity_ratio
    ACCD = accuracy_difference
    ACCR = accuracy_ratio
    ERRD = error_rate_difference
    ERRR = error_rate_ratio
    NPVD = negative_predictive_value_difference
    NPVR = negative_predictive_value_ratio
    EODDS = EOddsD = equalized_odds_difference
    EORATIO = EOddsR = equalized_odds_ratio
    AAOD = average_absolute_odds_difference
    TI = theil_index
