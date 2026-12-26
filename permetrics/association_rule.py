"""Evaluate the strength of a proposed association rule."""

import numpy as np

from permetrics.evaluator import Evaluator


class AssociationRuleMetric(Evaluator):
    """Measure a rule X -> Y from paired occurrence vectors, counts or transactions.

    Args:
        y_true: One binary antecedent indicator per transaction.
        y_pred: Matching consequent indicators.
        sample_weight: Optional nonnegative transaction frequencies.
        zero_division: Replacement for undefined ratios, default 0.
    """

    SUPPORT = {
        "SUP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "COV": {"type": "unknown", "range": "[0, 1]", "best": "unknown"},
        "CS": {"type": "unknown", "range": "[0, 1]", "best": "unknown"},
        "CONF": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "LIFT": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "LEV": {"type": "max", "range": "[-0.25, 0.25]", "best": "0.25"},
        "CONV": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "AV": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "CF": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "ZHANG": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "COS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "JAC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "KULC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ALLCONF": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MAXCONF": {"type": "max", "range": "[0, 1]", "best": "1"},
        "IR": {"type": "min", "range": "[0, 1]", "best": "0"},
        "OR": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "YQ": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "PHI": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "CHI2": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
    }

    def __init__(self, y_true=None, y_pred=None, *, sample_weight=None, zero_division=0):
        super().__init__(y_true, y_pred)
        self.sample_weight = sample_weight
        if not isinstance(zero_division, (float, int, np.floating, np.integer)) or not np.isfinite(zero_division):
            raise ValueError("zero_division must be a finite number.")
        self.zero_division = float(zero_division)

    @classmethod
    def from_counts(cls, n11, n10, n01, n00, *, zero_division=0):
        """Use frequencies for both, antecedent only, consequent only and neither."""
        return cls([1, 1, 0, 0], [1, 0, 1, 0], sample_weight=[n11, n10, n01, n00], zero_division=zero_division)

    @classmethod
    def from_transactions(cls, transactions, antecedent, consequent, **kwargs):
        """Test whether each basket contains every item in each nonempty disjoint itemset."""
        if isinstance(antecedent, (str, bytes)) or isinstance(consequent, (str, bytes)):
            raise ValueError("Pass collections of items, including for single-item rules.")
        left, right = set(antecedent), set(consequent)
        if not left or not right or left & right:
            raise ValueError("The itemsets must be nonempty and disjoint.")
        x, y = [], []
        for basket in transactions:
            if isinstance(basket, (str, bytes)):
                raise ValueError("Each transaction must be a collection of items.")
            items = set(basket)
            x.append(left <= items)
            y.append(right <= items)
        return cls(x, y, **kwargs)

    def get_processed_data(self, y_true=None, y_pred=None, sample_weight=None):
        """Return transaction frequencies in the order n11, n10, n01, n00."""
        x = np.asarray(self.y_true if y_true is None else y_true)
        y = np.asarray(self.y_pred if y_pred is None else y_pred)
        if x.ndim != 1 or not x.size or x.shape != y.shape:
            raise ValueError("Provide two aligned nonempty indicator vectors.")
        for values in (x, y):
            if values.dtype.kind not in "biuf" or not np.all((values == 0) | (values == 1)):
                raise ValueError("Occurrence indicators must be binary.")
        weight = self.sample_weight if sample_weight is None else sample_weight
        if weight is not None:
            weight = np.asarray(weight)
            if (weight.shape != x.shape or weight.dtype.kind not in "iuf" or not np.isfinite(weight).all()
                    or np.any(weight < 0) or not np.any(weight > 0)):
                raise ValueError("Use finite nonnegative transaction weights with positive sum.")
        codes = 2 * x.astype(int) + y.astype(int)
        return np.bincount(codes, weights=weight, minlength=4)[::-1].astype(float)

    def contingency_table(self, y_true=None, y_pred=None, sample_weight=None):
        """Return [[n11, n10], [n01, n00]] with presence before absence on each axis."""
        return self.get_processed_data(y_true, y_pred, sample_weight).reshape(2, 2)

    def _score(self, metric, y_true, y_pred, sample_weight):
        counts = self.get_processed_data(y_true, y_pred, sample_weight)
        total = counts.sum()
        a, b, c, d = counts / total
        x, y = a + b, a + c
        delta = a * d - b * c

        def ratio(num, den):
            return float(num / den) if den else self.zero_division

        if metric in ("SUP", "COV", "CS"):
            return float({"SUP": a, "COV": x, "CS": y}[metric])
        if metric in ("CONV", "OR"):
            num, den = (x * (b + d), b) if metric == "CONV" else (a * d, b * c)
            return np.inf if not den and num else ratio(num, den)
        if metric == "KULC":
            return (ratio(a, x) + ratio(a, y)) / 2 if x and y else self.zero_division
        if metric in ("PHI", "CHI2"):
            product = x * (c + d) * y * (b + d)
            if metric == "CHI2":
                return ratio(total * delta ** 2, product)
            return ratio(delta, np.sqrt(product))
        ratios = {
            "CONF": (a, x), "RC": (a, y), "LIFT": (a, x * y), "LEV": (delta, 1),
            "AV": (delta, x), "CF": (delta, x * (b + d)), "ZHANG": (delta, max(a * (c + d), x * c)),
            "COS": (a, np.sqrt(x * y)), "JAC": (a, a + b + c), "ALLCONF": (a, max(x, y)),
            "MAXCONF": (a, min(x, y)), "IR": (abs(b - c), a + b + c), "YQ": (delta, a * d + b * c),
        }
        return ratio(*ratios[metric])

    def support(self, y_true=None, y_pred=None, sample_weight=None):
        """Fraction of transactions containing both sides of the rule."""
        return self._score("SUP", y_true, y_pred, sample_weight)

    def coverage(self, y_true=None, y_pred=None, sample_weight=None):
        """Antecedent frequency, also called the coverage of the rule."""
        return self._score("COV", y_true, y_pred, sample_weight)

    def consequent_support(self, y_true=None, y_pred=None, sample_weight=None):
        """Baseline frequency of the consequent across transactions."""
        return self._score("CS", y_true, y_pred, sample_weight)

    def confidence(self, y_true=None, y_pred=None, sample_weight=None):
        """Probability of the consequent given the antecedent."""
        return self._score("CONF", y_true, y_pred, sample_weight)

    def reverse_confidence(self, y_true=None, y_pred=None, sample_weight=None):
        """Probability of the antecedent given the consequent."""
        return self._score("RC", y_true, y_pred, sample_weight)

    def lift(self, y_true=None, y_pred=None, sample_weight=None):
        """Compare the observed joint frequency with its value under independence."""
        return self._score("LIFT", y_true, y_pred, sample_weight)

    def leverage(self, y_true=None, y_pred=None, sample_weight=None):
        """Measure excess joint support above independence in probability units."""
        return self._score("LEV", y_true, y_pred, sample_weight)

    def conviction(self, y_true=None, y_pred=None, sample_weight=None):
        """Compare the expected and observed frequencies of counterexamples."""
        return self._score("CONV", y_true, y_pred, sample_weight)

    def added_value(self, y_true=None, y_pred=None, sample_weight=None):
        """Gain in confidence relative to the baseline consequent frequency."""
        return self._score("AV", y_true, y_pred, sample_weight)

    def certainty_factor(self, y_true=None, y_pred=None, sample_weight=None):
        """Normalize the confidence gain by the available improvement, following mlxtend."""
        return self._score("CF", y_true, y_pred, sample_weight)

    def zhangs_metric(self, y_true=None, y_pred=None, sample_weight=None):
        """Normalize leverage by the largest possible directional departure."""
        return self._score("ZHANG", y_true, y_pred, sample_weight)

    def cosine_similarity(self, y_true=None, y_pred=None, sample_weight=None):
        """Geometric mean of forward and reverse confidence."""
        return self._score("COS", y_true, y_pred, sample_weight)

    def jaccard_similarity(self, y_true=None, y_pred=None, sample_weight=None):
        """Fraction of transactions containing either side that contain both."""
        return self._score("JAC", y_true, y_pred, sample_weight)

    def kulczynski_index(self, y_true=None, y_pred=None, sample_weight=None):
        """Arithmetic mean of the two directional confidences."""
        return self._score("KULC", y_true, y_pred, sample_weight)

    def all_confidence(self, y_true=None, y_pred=None, sample_weight=None):
        """Take the smaller of the two directional confidences."""
        return self._score("ALLCONF", y_true, y_pred, sample_weight)

    def max_confidence(self, y_true=None, y_pred=None, sample_weight=None):
        """Take the larger of the two directional confidences."""
        return self._score("MAXCONF", y_true, y_pred, sample_weight)

    def imbalance_ratio(self, y_true=None, y_pred=None, sample_weight=None):
        """Measure the imbalance of the two marginal supports relative to their union."""
        return self._score("IR", y_true, y_pred, sample_weight)

    def odds_ratio(self, y_true=None, y_pred=None, sample_weight=None):
        """Compare the consequent odds with and without the antecedent."""
        return self._score("OR", y_true, y_pred, sample_weight)

    def yules_q(self, y_true=None, y_pred=None, sample_weight=None):
        """Express the cross-product association on a signed scale."""
        return self._score("YQ", y_true, y_pred, sample_weight)

    def phi_coefficient(self, y_true=None, y_pred=None, sample_weight=None):
        """Pearson correlation of the two binary occurrence indicators."""
        return self._score("PHI", y_true, y_pred, sample_weight)

    def chi_square(self, y_true=None, y_pred=None, sample_weight=None):
        """Pearson chi-square statistic of the two-by-two table without continuity correction."""
        return self._score("CHI2", y_true, y_pred, sample_weight)

    SUP = support_score = support
    COV = antecedent_support = coverage
    CS = consequent_support
    CONF = confidence_score = confidence
    RC = recall = reverse_confidence
    LIFT = lift
    LEV = leverage
    CONV = conviction
    AV = added_value
    CF = certainty_factor
    ZHANG = zhang_metric = zhangs_metric
    COS = cosine = cosine_similarity
    JAC = JSI = jaccard_similarity
    KULC = kulczynski = kulczynski_index
    ALLCONF = all_confidence
    MAXCONF = max_confidence
    IR = imbalance_ratio
    OR = odds_ratio
    YQ = yules_q
    PHI = phi_coefficient
    CHI2 = chi_square
