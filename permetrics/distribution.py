"""Distances and divergences for discrete and empirical distributions."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import distribution_util as du
from permetrics.utils.data_util import reduce_rows


class DistributionMetric(Evaluator):
    """Compare aligned probability vectors or rows of corresponding histograms.

    Args:
        y_true: Reference masses of shape (bins,) or (rows, bins).
        y_pred: Matching comparison masses in the same bin order.
        normalize: Normalize each row to unit mass. False requires probabilities.
        support: Distinct real coordinates for ordered distances, defaulting to bin indices.
        base: Logarithm base for information measures, default e.
        multi_output: "raw_values", "uniform_average" or relative row weights.

    Use from_samples for two raw samples, which can have different lengths.
    Undefined likelihood ratios with positive mass give infinite divergence.
    """

    SUPPORT = {
        "KLD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RKLD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "JD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "JSD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "JSDIST": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "CE": {"type": "min", "range": "[0, +inf)", "best": "H(p)"},
        "TVD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "HI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "HD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "TD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "CHI2": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "L1": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "L2": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "LINF": {"type": "min", "range": "[0, 1]", "best": "0"},
        "CAN": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "COS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "WD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "KS": {"type": "min", "range": "[0, 1]", "best": "0"},
        "ED": {"type": "min", "range": "[0, +inf)", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, *, normalize=True, support=None, base=np.e, multi_output="raw_values"):
        super().__init__(y_true, y_pred)
        if not isinstance(normalize, (bool, np.bool_)):
            raise ValueError("normalize must be boolean.")
        self.normalize = normalize
        self.support = support
        self.base = base
        self.multi_output = multi_output

    @classmethod
    def from_samples(cls, x, y, *, base=np.e):
        """Construct two empirical distributions over the union of their observed values."""
        x, y = du.samples(x, "x"), du.samples(y, "y")
        support, inverse = np.unique(np.concatenate((x, y)), return_inverse=True)
        p = np.bincount(inverse[:len(x)], minlength=len(support))
        q = np.bincount(inverse[len(x):], minlength=len(support))
        return cls(p, q, base=base, support=support)

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return two normalized probability matrices with matching rows and bins."""
        p = du.masses(self.y_true if y_true is None else y_true, "y_true", self.normalize)
        q = du.masses(self.y_pred if y_pred is None else y_pred, "y_pred", self.normalize)
        if p.shape != q.shape:
            raise ValueError("The mass vectors must have matching shapes and aligned bins.")
        return p, q

    def _score(self, metric, y_true, y_pred, multi_output, base=None, support=None):
        p, q = self.get_processed_data(y_true, y_pred)
        if metric in ("KLD", "RKLD", "JD", "JSD", "JSDIST", "CE"):
            scores = du.information(p, q, metric, self.base if base is None else base)
        elif metric in ("WD", "KS", "ED"):
            scores = du.ordered_score(p, q, metric, self.support if support is None else support)
        else:
            scores = du.bin_score(p, q, metric)
        return reduce_rows(scores, self.multi_output if multi_output is None else multi_output)

    def kullback_leibler_divergence(self, y_true=None, y_pred=None, *, multi_output=None, base=None):
        """Information lost when q approximates p. Positive p with zero q gives infinity."""
        return self._score("KLD", y_true, y_pred, multi_output, base=base)

    def reverse_kullback_leibler_divergence(self, y_true=None, y_pred=None, *, multi_output=None, base=None):
        """Exchange the roles of the two distributions in KL divergence."""
        return self._score("RKLD", y_true, y_pred, multi_output, base=base)

    def jeffreys_divergence(self, y_true=None, y_pred=None, *, multi_output=None, base=None):
        """Sum both directions of KL divergence, also used as the population stability index."""
        return self._score("JD", y_true, y_pred, multi_output, base=base)

    def jensen_shannon_divergence(self, y_true=None, y_pred=None, *, multi_output=None, base=None):
        """Average the two KL divergences to the midpoint distribution."""
        return self._score("JSD", y_true, y_pred, multi_output, base=base)

    def jensen_shannon_distance(self, y_true=None, y_pred=None, *, multi_output=None, base=None):
        """Take the square root of Jensen-Shannon divergence to obtain a metric."""
        return self._score("JSDIST", y_true, y_pred, multi_output, base=base)

    def cross_entropy(self, y_true=None, y_pred=None, *, multi_output=None, base=None):
        """Expected negative log probability assigned by q to outcomes drawn from p."""
        return self._score("CE", y_true, y_pred, multi_output, base=base)

    def total_variation_distance(self, y_true=None, y_pred=None, *, multi_output=None):
        """Maximum probability difference over all subsets of bins."""
        return self._score("TVD", y_true, y_pred, multi_output)

    def histogram_intersection(self, y_true=None, y_pred=None, *, multi_output=None):
        """Total probability shared by both histograms."""
        return self._score("HI", y_true, y_pred, multi_output)

    def bhattacharyya_coefficient(self, y_true=None, y_pred=None, *, multi_output=None):
        """Measure overlap by summing geometric means of the masses."""
        return self._score("BC", y_true, y_pred, multi_output)

    def bhattacharyya_distance(self, y_true=None, y_pred=None, *, multi_output=None):
        """Negative natural log of the Bhattacharyya coefficient, infinite for disjoint supports."""
        return self._score("BD", y_true, y_pred, multi_output)

    def hellinger_distance(self, y_true=None, y_pred=None, *, multi_output=None):
        """Normalized Euclidean distance between square-root probabilities."""
        return self._score("HD", y_true, y_pred, multi_output)

    def triangular_discrimination(self, y_true=None, y_pred=None, *, multi_output=None):
        """Weight squared mass differences by the reciprocal of pooled mass."""
        return self._score("TD", y_true, y_pred, multi_output)

    def pearson_chi_square_divergence(self, y_true=None, y_pred=None, *, multi_output=None):
        """Pearson divergence using q as reference. A missing reference bin can give infinity."""
        return self._score("CHI2", y_true, y_pred, multi_output)

    def manhattan_distance(self, y_true=None, y_pred=None, *, multi_output=None):
        """Sum absolute differences across bins, equal to twice total variation."""
        return self._score("L1", y_true, y_pred, multi_output)

    def euclidean_distance(self, y_true=None, y_pred=None, *, multi_output=None):
        """Euclidean distance between corresponding probability vectors."""
        return self._score("L2", y_true, y_pred, multi_output)

    def chebyshev_distance(self, y_true=None, y_pred=None, *, multi_output=None):
        """Largest absolute difference in any one bin."""
        return self._score("LINF", y_true, y_pred, multi_output)

    def canberra_distance(self, y_true=None, y_pred=None, *, multi_output=None):
        """Sum relative per-bin differences and skip bins empty in both distributions."""
        return self._score("CAN", y_true, y_pred, multi_output)

    def cosine_similarity(self, y_true=None, y_pred=None, *, multi_output=None):
        """Compare the directions of the two probability vectors."""
        return self._score("COS", y_true, y_pred, multi_output)

    def wasserstein_distance(self, y_true=None, y_pred=None, *, multi_output=None, support=None):
        """First Wasserstein distance on an ordered one-dimensional support."""
        return self._score("WD", y_true, y_pred, multi_output, support=support)

    def kolmogorov_smirnov_distance(self, y_true=None, y_pred=None, *, multi_output=None, support=None):
        """Largest absolute CDF difference, without a significance test."""
        return self._score("KS", y_true, y_pred, multi_output, support=support)

    def energy_distance(self, y_true=None, y_pred=None, *, multi_output=None, support=None):
        """Energy distance on the real line using the square-root convention."""
        return self._score("ED", y_true, y_pred, multi_output, support=support)

    KLD = KL = kl_divergence = kullback_leibler_divergence
    RKLD = reverse_kl_divergence = reverse_kullback_leibler_divergence
    JD = PSI = population_stability_index = jeffreys_divergence
    JSD = js_divergence = jensen_shannon_divergence
    JSDIST = js_distance = jensen_shannon_distance
    CE = cross_entropy
    TVD = TV = total_variation_distance
    HI = histogram_intersection
    BC = bhattacharyya_coefficient
    BD = bhattacharyya_distance
    HD = hellinger = hellinger_distance
    TD = triangular_discrimination
    CHI2 = pearson_chi_square_divergence
    L1 = manhattan_distance
    L2 = euclidean_distance
    LINF = chebyshev_distance
    CAN = canberra_distance
    COS = cosine_similarity
    WD = W1 = EMD = earth_movers_distance = wasserstein_distance
    KS = ks_statistic = kolmogorov_smirnov_distance
    ED = energy_distance
