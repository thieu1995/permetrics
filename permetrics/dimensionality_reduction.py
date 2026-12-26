"""Evaluate the geometry of a low-dimensional representation."""

import numpy as np
from scipy.stats import kendalltau, rankdata

from permetrics.evaluator import Evaluator
from permetrics.utils import dimensionality_reduction_util as du


class DimensionalityReductionMetric(Evaluator):
    """Compare aligned observations in original and embedded spaces.

    Args:
        y_true: Original feature matrix, one sample per row.
        y_pred: Embedding with the same samples in the same order.
        k: Neighborhood size, default 1.
        metric: SciPy distance name, callable, or "precomputed" for square distances.
        embedding_metric: Distance for y_pred, defaulting to metric.
    """

    SUPPORT = {
        "TW": {"type": "max", "range": "[0, 1]", "best": "1"},
        "CT": {"type": "max", "range": "[0, 1]", "best": "1"},
        "QNX": {"type": "max", "range": "[0, 1]", "best": "1"},
        "LCMC": {"type": "max", "range": "[-1, 1]", "best": "1 - k / (n - 1)"},
        "RNX": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "NJS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AUC_RNX": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "RS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "NS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "SE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "DMAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "DRMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "PCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "SCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "KTAU": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "RV": {"type": "min", "range": "[0, 1]", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, *, k=1, metric="euclidean", embedding_metric=None):
        super().__init__(y_true, y_pred)
        self.k = k
        self.metric = metric
        self.embedding_metric = metric if embedding_metric is None else embedding_metric

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return condensed original and embedded distance vectors."""
        original = du.distances(self.y_true if y_true is None else y_true, self.metric, "y_true")
        embedded = du.distances(self.y_pred if y_pred is None else y_pred, self.embedding_metric, "y_pred")
        if original.size != embedded.size:
            raise ValueError("Both inputs must have the same number of samples.")
        return original, embedded

    def _ranks(self, y_true, y_pred):
        original, embedded = self.get_processed_data(y_true, y_pred)
        return du.ranks(original), du.ranks(embedded)

    def co_ranking_matrix(self, y_true=None, y_pred=None):
        """Count ordered non-self pairs by original rank (rows) and embedded rank (columns)."""
        first, second = self._ranks(y_true, y_pred)
        n = len(first)
        valid = first < n
        result = np.zeros((n - 1, n - 1), dtype=int)
        np.add.at(result, (first[valid] - 1, second[valid] - 1), 1)
        return result

    def _local(self, name, y_true, y_pred, k):
        return du.neighborhood_score(*self._ranks(y_true, y_pred), self.k if k is None else k, name)

    def _global(self, name, y_true, y_pred):
        x, y = self.get_processed_data(y_true, y_pred)
        if name == "RS":
            return float(np.sum((x - y) ** 2))
        if name == "DMAE":
            return float(np.mean(np.abs(x - y)))
        if name == "DRMSE":
            return float(np.sqrt(np.mean((x - y) ** 2)))
        if name in ("NS", "SE"):
            if not np.any(x):
                raise ValueError("At least one original distance must be positive.")
            if name == "NS":
                return float(np.linalg.norm(x - y) / np.linalg.norm(x))
            keep = x > 0
            return float(np.sum((x[keep] - y[keep]) ** 2 / x[keep]) / x.sum())
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            raise ValueError("Distance correlations require two nonconstant distance vectors.")
        if name == "KTAU":
            return float(kendalltau(x, y).statistic)
        if name == "SCC":
            x, y = rankdata(x), rankdata(y)
        correlation = float(np.corrcoef(x, y)[0, 1])
        return 1 - correlation ** 2 if name == "RV" else correlation

    def trustworthiness(self, y_true=None, y_pred=None, k=None):
        """Penalize neighbors introduced by the embedding according to their original ranks."""
        return self._local("TW", y_true, y_pred, k)

    def continuity(self, y_true=None, y_pred=None, k=None):
        """Penalize original neighbors lost in the embedding according to their new ranks."""
        return self._local("CT", y_true, y_pred, k)

    def neighborhood_preservation(self, y_true=None, y_pred=None, k=None):
        """Measure the fraction of original k-nearest neighbors retained per observation."""
        return self._local("QNX", y_true, y_pred, k)

    def local_continuity_meta_criterion(self, y_true=None, y_pred=None, k=None):
        """Subtract the expected overlap of two random neighborhoods from QNX."""
        return self._local("LCMC", y_true, y_pred, k)

    def adjusted_neighborhood_preservation(self, y_true=None, y_pred=None, k=None):
        """Normalize neighborhood overlap so random neighborhoods score zero and identical ones score one."""
        return self._local("RNX", y_true, y_pred, k)

    def neighborhood_jaccard_similarity(self, y_true=None, y_pred=None, k=None):
        """Average the Jaccard similarity of the two neighbor sets for each observation."""
        return self._local("NJS", y_true, y_pred, k)

    def area_under_rnx_curve(self, y_true=None, y_pred=None):
        """Average RNX across neighborhood sizes with reciprocal weights to emphasize local structure."""
        return self._local("AUC_RNX", y_true, y_pred, None)

    def raw_stress(self, y_true=None, y_pred=None):
        """Sum squared changes in pairwise distances, counting each unordered pair once."""
        return self._global("RS", y_true, y_pred)

    def normalized_stress(self, y_true=None, y_pred=None):
        """Normalize the distance residual norm by the original distance norm."""
        return self._global("NS", y_true, y_pred)

    def sammon_error(self, y_true=None, y_pred=None):
        """Weight short original distances more heavily and omit zero-distance pairs."""
        return self._global("SE", y_true, y_pred)

    def distance_mean_absolute_error(self, y_true=None, y_pred=None):
        """Measure the mean absolute distance change across all unordered pairs."""
        return self._global("DMAE", y_true, y_pred)

    def distance_root_mean_squared_error(self, y_true=None, y_pred=None):
        """Use the root mean squared distance change to emphasize large distortions."""
        return self._global("DRMSE", y_true, y_pred)

    def pearson_correlation_coefficient(self, y_true=None, y_pred=None):
        """Compute the Pearson correlation of the two condensed distance vectors."""
        return self._global("PCC", y_true, y_pred)

    def spearman_correlation_coefficient(self, y_true=None, y_pred=None):
        """Compare pairwise distance ranks, assigning average ranks to tied distances."""
        return self._global("SCC", y_true, y_pred)

    def kendall_tau(self, y_true=None, y_pred=None):
        """Compare distance orderings with Kendall tau-b, correcting for ties in either vector."""
        return self._global("KTAU", y_true, y_pred)

    def residual_variance(self, y_true=None, y_pred=None):
        """Measure the distance variance left unexplained by a linear fit."""
        return self._global("RV", y_true, y_pred)

    TW = TR = trustworthiness
    CT = CONT = continuity
    QNX = knn_preservation = neighborhood_preservation
    LCMC = local_continuity_meta_criterion
    RNX = adjusted_neighborhood_preservation
    NJS = neighborhood_jaccard_similarity
    AUC_RNX = area_under_rnx_curve
    RS = raw_stress
    NS = stress = normalized_stress
    SE = sammon_error
    DMAE = distance_mean_absolute_error
    DRMSE = distance_root_mean_squared_error
    PCC = pearson_correlation_coefficient
    SCC = spearman_correlation_coefficient
    KTAU = kendall_tau_b = kendall_tau
    RV = residual_variance
