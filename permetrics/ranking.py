"""Query-level ranking and retrieval evaluation."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import ranking_util as ru


class RankingMetric(Evaluator):
    """Evaluate rankings per query, then aggregate the query scores.

    Args:
        y_true: Non-negative relevance grades aligned with candidate scores.
            For input_format="items", pass relevant IDs or an ID-to-grade mapping.
        y_pred: Candidate scores (higher is better), or retrieved IDs in rank order.
            Use vectors for a single query or nested rows for multiple queries.
            Queries can have different lengths.
        input_format: "scores" (default) or "items".
        relevance_threshold: Minimum relevant grade for binary measures. Default 1.
        multi_output: "uniform_average" (default), "raw_values" or query weights.
        force_finite: Replace undefined scores before aggregation. Default True.
        finite_value: Replacement for an undefined score. Default 0.

    Arguments supplied to a method override the corresponding instance values.
    Rank cutoffs are one-based. Equal scores retain candidate order for binary
    retrieval metrics and ERR. Gain metrics average tied gains by default.
    """

    SUPPORT = {
        "P": {"type": "max", "range": "[0, 1]", "best": "1"},
        "R": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "HR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MAP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MRR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "IP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "IAP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BPREF": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RBP": {"type": "max", "range": "[0, 1]", "best": "unknown"},
        "CG": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "DCG": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "NDCG": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ERR": {"type": "max", "range": "[0, 1]", "best": "unknown"},
        "ARP": {"type": "min", "range": "[1, +inf)", "best": "1"},
        "OPA": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "KTAU": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "SCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
    }

    def __init__(self, y_true=None, y_pred=None, *, input_format="scores", relevance_threshold=1,
                 multi_output="uniform_average", force_finite=True, finite_value=0.0):
        super().__init__(y_true, y_pred)
        self.input_format = input_format
        self.relevance_threshold = relevance_threshold
        self.multi_output = multi_output
        self.force_finite = force_finite
        self.finite_value = finite_value

    @classmethod
    def get_support(cls, name=None, verbose=True):
        """Return the optimization direction, range and best value for a short name or 'all'."""
        if name != "all" and name not in cls.SUPPORT:
            raise ValueError(f"RankingMetric doesn't support metric named: {name}")
        selected = cls.SUPPORT if name == "all" else {name: cls.SUPPORT[name]}
        if verbose:
            for key, value in selected.items():
                print(f"Metric {key}: {value}")
        return selected if name == "all" else selected[name]

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return validated queries, with each candidate list sorted by descending score."""
        target = self.y_true if y_true is None else y_true
        prediction = self.y_pred if y_pred is None else y_pred
        return ru.format_ranking_data(target, prediction, self.input_format)

    def _aggregate(self, results, multi_output=None, force_finite=None, finite_value=None):
        output = self.multi_output if multi_output is None else multi_output
        force = self.force_finite if force_finite is None else force_finite
        fallback = self.finite_value if finite_value is None else finite_value
        return ru.aggregate(results, output, force, fallback)

    def _threshold(self, relevance_threshold):
        threshold = self.relevance_threshold if relevance_threshold is None else relevance_threshold
        threshold = ru.check_number(threshold, "relevance_threshold")
        if threshold <= 0:
            raise ValueError("relevance_threshold must be positive.")
        return threshold

    def _binary(self, calculate, y_true, y_pred, k, relevance_threshold=None, **kwargs):
        k = ru.check_cutoff(k)
        threshold = self._threshold(relevance_threshold)
        queries = self.get_processed_data(y_true, y_pred)
        return self._aggregate([calculate(ru.binary_ranking(q, k, threshold)) for q in queries], **kwargs)

    def precision_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Fraction of k positions that are relevant. Missing positions count as misses."""
        def precision(row):
            return row.hits.sum() / row.depth if row.depth else 0.0

        return self._binary(precision, y_true, y_pred, k, **kwargs)

    def recall_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Fraction of all relevant items found by rank k."""
        def recall(row):
            return row.hits.sum() / row.total if row.total else np.nan

        return self._binary(recall, y_true, y_pred, k, **kwargs)

    def f1_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Harmonic mean of precision and recall at k, computed before averaging."""
        def f1(row):
            return 2 * row.hits.sum() / (row.depth + row.total) if row.depth + row.total else np.nan

        return self._binary(f1, y_true, y_pred, k, **kwargs)

    def hit_rate_at_k(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Fraction of queries with at least one relevant result in the top k."""
        return self._binary(lambda row: row.hits.any(), y_true, y_pred, k, **kwargs)

    def r_precision(self, y_true=None, y_pred=None, **kwargs):
        """Precision at the number of relevant items in each query."""
        def r_prec(row):
            return row.hits[:row.total].sum() / row.total if row.total else np.nan

        return self._binary(r_prec, y_true, y_pred, None, **kwargs)

    def mean_average_precision(self, y_true=None, y_pred=None, k=None, denominator="total", **kwargs):
        """Mean of query average precisions, optionally truncated at k.

        Divide the sum of precisions at hits by all relevant items ("total",
        trec_eval) or by min(k, relevant items) ("min", RecBole).
        """
        if denominator not in ("total", "min"):
            raise ValueError("denominator must be 'total' or 'min'.")
        return self._binary(lambda row: ru.average_precision(row, denominator), y_true, y_pred, k, **kwargs)

    def mean_reciprocal_rank(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Mean reciprocal rank of the first relevant item, zero if absent by k."""
        return self._binary(ru.reciprocal_rank, y_true, y_pred, k, **kwargs)

    def interpolated_precision(self, y_true=None, y_pred=None, recall_level=0.5, k=None, **kwargs):
        """Best precision attained at or above the specified recall in [0, 1]."""
        level = ru.check_number(recall_level, "recall_level")
        if not 0 <= level <= 1:
            raise ValueError("recall_level must be in [0, 1].")
        return self._binary(lambda row: ru.interpolated_precision(row, [level]), y_true, y_pred, k, **kwargs)

    def eleven_point_average_precision(self, y_true=None, y_pred=None, k=None, **kwargs):
        """Average interpolated precision at recall 0, 0.1, ..., 1."""
        levels = np.arange(11) / 10
        return self._binary(lambda row: ru.interpolated_precision(row, levels), y_true, y_pred, k, **kwargs)

    def binary_preference(self, y_true=None, y_pred=None, relevance_threshold=None, **kwargs):
        """TREC bpref. Use explicit ID-to-grade mappings to exclude unjudged results."""
        threshold = self._threshold(relevance_threshold)
        queries = self.get_processed_data(y_true, y_pred)
        return self._aggregate([ru.binary_preference(q, threshold) for q in queries], **kwargs)

    def rank_biased_precision(self, y_true=None, y_pred=None, k=None, p=0.8, **kwargs):
        """Geometrically discounted binary relevance with persistence p in [0, 1)."""
        p = ru.check_number(p, "p")
        if not 0 <= p < 1:
            raise ValueError("p must be in [0, 1).")
        return self._binary(lambda row: ru.rank_biased_precision(row, p), y_true, y_pred, k, **kwargs)

    def _gain(self, y_true, y_pred, k, gain, ignore_ties, discount=False, normalize=False, **kwargs):
        k = ru.check_cutoff(k)
        if gain not in ("linear", "exponential"):
            raise ValueError("gain must be 'linear' or 'exponential'.")
        if not isinstance(ignore_ties, (bool, np.bool_)):
            raise ValueError("ignore_ties must be a boolean.")
        queries = self.get_processed_data(y_true, y_pred)
        results = [ru.cumulative_gain(q, k, gain, ignore_ties, discount, normalize) for q in queries]
        return self._aggregate(results, **kwargs)

    def cumulative_gain(self, y_true=None, y_pred=None, k=None, gain="linear", ignore_ties=False, **kwargs):
        """Sum linear or exponential gains through rank k, averaging tied gains by default."""
        return self._gain(y_true, y_pred, k, gain, ignore_ties, **kwargs)

    def discounted_cumulative_gain(self, y_true=None, y_pred=None, k=None, gain="linear", ignore_ties=False, **kwargs):
        """DCG with base-2 logarithmic discount. Set ignore_ties=True for stable input order."""
        return self._gain(y_true, y_pred, k, gain, ignore_ties, discount=True, **kwargs)

    def normalized_discounted_cumulative_gain(self, y_true=None, y_pred=None, k=None, gain="linear", ignore_ties=False, **kwargs):
        """Divide DCG by ideal DCG at the same cutoff, including missed relevant items."""
        return self._gain(y_true, y_pred, k, gain, ignore_ties, discount=True, normalize=True, **kwargs)

    def expected_reciprocal_rank(self, y_true=None, y_pred=None, k=None, max_grade=None, **kwargs):
        """Expected reciprocal rank under the graded cascade model.

        max_grade defaults to the largest judgment across all queries in this
        call. Specify the scale maximum explicitly to compare different batches.
        """
        k = ru.check_cutoff(k)
        queries = self.get_processed_data(y_true, y_pred)
        observed = max(float(q.pool.max(initial=0)) for q in queries)
        if max_grade is None:
            max_grade = observed
        else:
            max_grade = ru.check_number(max_grade, "max_grade")
            if max_grade <= 0 or max_grade < observed:
                raise ValueError("max_grade must be positive and cover all observed grades.")
        return self._aggregate([ru.expected_reciprocal_rank(q, k, max_grade) for q in queries], **kwargs)

    def _full_ranking(self, calculate, y_true, y_pred, **kwargs):
        if self.input_format != "scores":
            raise ValueError("This metric requires a complete candidate list with input_format='scores'.")
        queries = self.get_processed_data(y_true, y_pred)
        return self._aggregate([calculate(q) for q in queries], **kwargs)

    def average_relevance_position(self, y_true=None, y_pred=None, **kwargs):
        """Relevance-weighted mean position in each complete list. Lower is better."""
        return self._full_ranking(ru.average_relevance_position, y_true, y_pred, **kwargs)

    def ordered_pair_accuracy(self, y_true=None, y_pred=None, **kwargs):
        """Fraction of unequal-grade pairs ordered correctly. Score ties count as errors."""
        return self._full_ranking(ru.ordered_pair_accuracy, y_true, y_pred, **kwargs)

    def area_under_roc_curve(self, y_true=None, y_pred=None, relevance_threshold=None, **kwargs):
        """Per-query binary ROC AUC with half credit for equal scores."""
        threshold = self._threshold(relevance_threshold)
        return self._full_ranking(lambda q: ru.roc_auc(q, threshold), y_true, y_pred, **kwargs)

    def kendall_tau(self, y_true=None, y_pred=None, **kwargs):
        """Kendall's tau-b between relevance and predicted scores for each query."""
        return self._full_ranking(ru.kendall_tau, y_true, y_pred, **kwargs)

    def spearman_rank_correlation(self, y_true=None, y_pred=None, **kwargs):
        """Spearman's rho between relevance and predicted scores for each query."""
        return self._full_ranking(ru.spearman_correlation, y_true, y_pred, **kwargs)

    P = precision_at_k
    R = recall_at_k
    F1 = f1_at_k
    HR = hit_rate_at_k
    RP = r_precision
    MAP = mean_average_precision
    MRR = mean_reciprocal_rank
    IP = interpolated_precision
    IAP = eleven_point_average_precision
    BPREF = binary_preference
    RBP = rank_biased_precision
    CG = cumulative_gain
    DCG = discounted_cumulative_gain
    NDCG = normalized_discounted_cumulative_gain
    ERR = expected_reciprocal_rank
    ARP = average_relevance_position
    OPA = ordered_pair_accuracy
    AUC = area_under_roc_curve
    KTAU = kendall_tau
    SCC = spearman_rank_correlation
