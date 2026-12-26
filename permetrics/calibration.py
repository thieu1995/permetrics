"""Reliability diagrams, calibration errors and probabilistic scoring rules."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import calibration_util as cu


class CalibrationMetric(Evaluator):
    """Check binary event probabilities or multiclass predictions.

    Args:
        y_true: Binary labels, class indices, or one-hot rows.
        y_pred: Positive probabilities or a matrix with one column per class.
        n_bins: Number of bins for calibration errors.
        strategy: Uniform widths or quantile edges for reliability diagrams.
        mode: Auto uses positive events for vectors and top-label correctness
            for matrices. Choose 'positive' or 'top_label' explicitly for binary data.
    """

    SUPPORT = {
        "ECE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "MCE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "RMSCE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "BIAS": {"type": "unknown", "range": "[-1, 1]", "best": "0"},
        "SCE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "ACE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "BS": {"type": "min", "range": "[0, 2]", "best": "0"},
        "BSS": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "NLL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "REL": {"type": "min", "range": "[0, 1]", "best": "0"},
        "RES": {"type": "max", "range": "[0, 1]", "best": "1"},
        "UNC": {"type": "unknown", "range": "[0, 1]", "best": "unknown"},
        "BBS": {"type": "min", "range": "[0, 1]", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, *, n_bins=10, strategy="uniform", mode="auto"):
        super().__init__(y_true, y_pred)
        self.n_bins = n_bins
        self.strategy = strategy
        self.mode = mode

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return aligned probabilities and targets, preserving binary vectors."""
        return cu.probabilities(self.y_true if y_true is None else y_true, self.y_pred if y_pred is None else y_pred)

    def calibration_curve(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None, return_counts=False):
        """Return observed frequencies, mean confidences and optionally counts, omitting empty bins."""
        truth, pred = cu.binary_event(*self.get_processed_data(y_true, y_pred), self.mode if mode is None else mode)
        result = cu.bin_means(truth, pred, self.n_bins if n_bins is None else n_bins, self.strategy if strategy is None else strategy)
        return result if return_counts else result[:2]

    def _score(self, metric, y_true, y_pred, n_bins, strategy, mode):
        freq, conf, count = self.calibration_curve(y_true, y_pred, n_bins=n_bins, strategy=strategy, mode=mode, return_counts=True)
        gap = conf - freq
        if metric == "MCE":
            return float(np.max(np.abs(gap)))
        if metric == "ECE":
            return float(np.average(np.abs(gap), weights=count))
        if metric == "BIAS":
            return float(np.average(gap, weights=count))
        rel = np.average(gap ** 2, weights=count)
        if metric == "REL":
            return float(rel)
        if metric == "RMSCE":
            return float(np.sqrt(rel))
        mean = np.average(freq, weights=count)
        res = np.average((freq - mean) ** 2, weights=count)
        unc = mean * (1 - mean)
        if metric == "UNC":
            return float(unc)
        if metric == "RES":
            return float(res)
        return float(rel - res + unc)

    def expected_calibration_error(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Mean absolute calibration gap weighted by bin frequency."""
        return self._score("ECE", y_true, y_pred, n_bins, strategy, mode)

    def maximum_calibration_error(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Largest absolute gap among occupied bins."""
        return self._score("MCE", y_true, y_pred, n_bins, strategy, mode)

    def root_mean_squared_calibration_error(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Root mean squared calibration gap weighted by bin frequency."""
        return self._score("RMSCE", y_true, y_pred, n_bins, strategy, mode)

    def calibration_bias(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Signed mean confidence minus observed frequency. Positive values indicate overprediction."""
        return self._score("BIAS", y_true, y_pred, n_bins, strategy, mode)

    def static_calibration_error(self, y_true=None, y_pred=None, *, n_bins=None):
        """Mean classwise calibration error using fixed-width probability bins."""
        return cu.classwise(*self.get_processed_data(y_true, y_pred), self.n_bins if n_bins is None else n_bins, adaptive=False)

    def adaptive_calibration_error(self, y_true=None, y_pred=None, *, n_bins=None):
        """Average classwise absolute gaps in equal-count bins, splitting tied scores in stable order."""
        return cu.classwise(*self.get_processed_data(y_true, y_pred), self.n_bins if n_bins is None else n_bins, adaptive=True)

    def brier_score(self, y_true=None, y_pred=None):
        """Mean squared probability error, summed over classes for a probability matrix."""
        truth, pred = self.get_processed_data(y_true, y_pred)
        return float(np.sum((pred - truth) ** 2) / len(pred))

    def brier_skill_score(self, y_true=None, y_pred=None):
        """Improvement in Brier score over constant empirical class frequencies."""
        truth, pred = self.get_processed_data(y_true, y_pred)
        baseline = np.sum((truth - truth.mean(axis=0)) ** 2)
        if baseline == 0:
            raise ValueError("A constant target gives a zero baseline Brier score.")
        return float(1 - np.sum((pred - truth) ** 2) / baseline)

    def negative_log_likelihood(self, y_true=None, y_pred=None):
        """Mean negative log probability assigned to the observed class, in nats."""
        truth, pred = self.get_processed_data(y_true, y_pred)
        p = np.where(truth, pred, 1 - pred) if pred.ndim == 1 else np.sum(pred * truth, axis=1)
        return float(-np.mean(np.log(np.maximum(p, np.finfo(float).eps))))

    def reliability(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Reliability term of the binned Brier decomposition."""
        return self._score("REL", y_true, y_pred, n_bins, strategy, mode)

    def resolution(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Variation of bin event frequencies around the overall event frequency."""
        return self._score("RES", y_true, y_pred, n_bins, strategy, mode)

    def uncertainty(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Bernoulli variance of the event used for the calibration curve."""
        return self._score("UNC", y_true, y_pred, n_bins, strategy, mode)

    def binned_brier_score(self, y_true=None, y_pred=None, *, n_bins=None, strategy=None, mode=None):
        """Brier score after replacing individual confidences by their bin means."""
        return self._score("BBS", y_true, y_pred, n_bins, strategy, mode)

    ECE = expected_calibration_error
    MCE = maximum_calibration_error
    RMSCE = root_mean_squared_calibration_error
    BIAS = calibration_bias
    SCE = classwise_calibration_error = static_calibration_error
    ACE = adaptive_calibration_error
    BS = BRIER = brier_score
    BSS = brier_skill_score
    NLL = log_loss = negative_log_likelihood
    REL = reliability
    RES = resolution
    UNC = uncertainty
    BBS = binned_brier_score
