"""Evaluate ranked recommendations and their catalog-wide effects."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.ranking import RankingMetric
from permetrics.utils import recommendation_util as ru
from permetrics.utils.data_util import reduce_rows
from permetrics.utils.ranking_util import check_cutoff


class RecommendationMetric(Evaluator):
    """Compare held-out relevant item IDs with ordered lists, one row per user.

    Args:
        y_true: Relevant item IDs or one collection per user.
        y_pred: Ranked item IDs, most desirable first.
        k: Optional cutoff. By default use each complete list.
        catalog: Universe of available items, including unexposed items.
        popularity: Mapping from item ID to historical interaction count.
        item_features: Mapping from item ID to a nonzero attribute vector.
        baseline: Reference lists for unexpectedness and serendipity.
    """

    SUPPORT = {
        "P": {"type": "max", "range": "[0, 1]", "best": "1"},
        "R": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "HR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MAP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MRR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NDCG": {"type": "max", "range": "[0, 1]", "best": "1"},
        "CC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "UC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ENT": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "GINI": {"type": "min", "range": "[0, 1]", "best": "0"},
        "POP": {"type": "unknown", "range": "[0, +inf)", "best": "unknown"},
        "NOV": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "PER": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ILD": {"type": "max", "range": "[0, +inf)", "best": "unknown"},
        "UNEXP": {"type": "max", "range": "[0, 1]", "best": "1"},
        "SER": {"type": "max", "range": "[0, 1]", "best": "1"},
    }

    def __init__(self, y_true=None, y_pred=None, *, k=None, catalog=None, popularity=None, item_features=None, baseline=None):
        super().__init__(y_true, y_pred)
        self.k = k
        self.catalog = catalog
        self.popularity = popularity
        self.item_features = item_features
        self.baseline = baseline

    def _lists(self, y_pred, k):
        depth = check_cutoff(self.k if k is None else k)
        rows = ru.rows(self.y_pred if y_pred is None else y_pred, "y_pred")
        return [row[:depth] for row in rows], depth

    def get_processed_data(self, y_true=None, y_pred=None, k=None):
        """Return aligned user relevance sets and truncated recommendations."""
        lists, _ = self._lists(y_pred, k)
        return ru.aligned(self.y_true if y_true is None else y_true, "y_true", len(lists)), lists

    def _rank(self, name, y_true, y_pred, k, multi_output, **kwargs):
        truth, lists = self.get_processed_data(y_true, y_pred, k)
        ranking = RankingMetric(truth, lists, input_format="items", multi_output=multi_output)
        return getattr(ranking, name)(k=self.k if k is None else k, **kwargs)

    def _exposure(self, y_pred, k, catalog):
        lists, _ = self._lists(y_pred, k)
        return ru.exposure(lists, self.catalog if catalog is None else catalog)

    def _surprise(self, y_pred, k, baseline, multi_output, truth=None):
        lists, depth = self._lists(y_pred, k)
        reference = ru.aligned(self.baseline if baseline is None else baseline, "baseline", len(lists), ordered=True)
        scores = []
        for i, row in enumerate(lists):
            new = set(row).difference(reference[i][:depth])
            if truth is not None:
                new.intersection_update(truth[i])
            scores.append(len(new) / len(row) if row else 0.0)
        return reduce_rows(scores, multi_output)

    def precision_at_k(self, y_true=None, y_pred=None, k=None, *, multi_output="uniform_average"):
        """Share of recommendation slots occupied by held-out relevant items."""
        return self._rank("P", y_true, y_pred, k, multi_output)

    def recall_at_k(self, y_true=None, y_pred=None, k=None, *, multi_output="uniform_average"):
        """Fraction of a user's relevant items recovered by the list."""
        return self._rank("R", y_true, y_pred, k, multi_output)

    def f1_at_k(self, y_true=None, y_pred=None, k=None, *, multi_output="uniform_average"):
        """Harmonic mean of precision and recall per user."""
        return self._rank("F1", y_true, y_pred, k, multi_output)

    def hit_rate_at_k(self, y_true=None, y_pred=None, k=None, *, multi_output="uniform_average"):
        """Fraction of users receiving at least one relevant recommendation."""
        return self._rank("HR", y_true, y_pred, k, multi_output)

    def mean_average_precision(self, y_true=None, y_pred=None, k=None, denominator="total", *, multi_output="uniform_average"):
        """Average precision at hits, normalized by all relevant items by default."""
        return self._rank("MAP", y_true, y_pred, k, multi_output, denominator=denominator)

    def mean_reciprocal_rank(self, y_true=None, y_pred=None, k=None, *, multi_output="uniform_average"):
        """Reciprocal rank of the first hit, with zero for no hit."""
        return self._rank("MRR", y_true, y_pred, k, multi_output)

    def normalized_discounted_cumulative_gain(self, y_true=None, y_pred=None, k=None, *, multi_output="uniform_average"):
        """Discount hits by rank and compare with the best possible order."""
        return self._rank("NDCG", y_true, y_pred, k, multi_output)

    def catalog_coverage(self, y_pred=None, k=None, *, catalog=None):
        """Share of catalog items reaching at least one user."""
        counts = self._exposure(y_pred, k, catalog)
        return float(np.mean(counts > 0))

    def user_coverage(self, y_pred=None, k=None):
        """Fraction of users receiving at least one recommendation."""
        lists, _ = self._lists(y_pred, k)
        return sum(bool(row) for row in lists) / len(lists)

    def exposure_entropy(self, y_pred=None, k=None, *, catalog=None):
        """Shannon entropy of recommendation exposures in bits."""
        counts = self._exposure(y_pred, k, catalog)
        if not counts.any():
            return 0.0
        p = counts[counts > 0] / counts.sum()
        return float(-p @ np.log2(p))

    def gini_index(self, y_pred=None, k=None, *, catalog=None):
        """Measure exposure inequality including catalog items with no exposure."""
        counts = self._exposure(y_pred, k, catalog)
        if not counts.any():
            return 0.0
        n = len(counts)
        return float((2 * np.arange(1, n + 1) - n - 1) @ np.sort(counts) / (n * counts.sum()))

    def average_popularity(self, y_pred=None, k=None, *, popularity=None, multi_output="uniform_average"):
        """Average historical interaction count of the recommended items."""
        lists, _ = self._lists(y_pred, k)
        values = ru.popularity_scores(lists, self.popularity if popularity is None else popularity, novelty=False)
        return reduce_rows(values, multi_output)

    def novelty(self, y_pred=None, k=None, *, popularity=None, multi_output="uniform_average"):
        """Mean self-information in bits based on historical interaction frequencies."""
        lists, _ = self._lists(y_pred, k)
        values = ru.popularity_scores(lists, self.popularity if popularity is None else popularity, novelty=True)
        return reduce_rows(values, multi_output)

    def personalization(self, y_pred=None, k=None):
        """Mean Jaccard distance between recommendation lists of distinct users."""
        return ru.personalization(self._lists(y_pred, k)[0])

    def intra_list_diversity(self, y_pred=None, k=None, *, item_features=None, multi_output="uniform_average"):
        """Mean pairwise cosine distance between supplied item attribute vectors."""
        features = self.item_features if item_features is None else item_features
        lists, _ = self._lists(y_pred, k)
        return reduce_rows([ru.diversity(row, features) for row in lists], multi_output)

    def unexpectedness(self, y_pred=None, k=None, *, baseline=None, multi_output="uniform_average"):
        """Fraction of items absent from a baseline recommendation list."""
        return self._surprise(y_pred, k, baseline, multi_output)

    def serendipity(self, y_true=None, y_pred=None, k=None, *, baseline=None, multi_output="uniform_average"):
        """Fraction of recommendations both relevant and absent from the baseline."""
        truth, _ = self.get_processed_data(y_true, y_pred, k)
        return self._surprise(y_pred, k, baseline, multi_output, truth)

    P = PAK = precision_at_k
    R = RAK = recall_at_k
    F1 = F1K = f1_at_k
    HR = hit_rate = hit_rate_at_k
    MAP = mean_average_precision
    MRR = mean_reciprocal_rank
    NDCG = ndcg_at_k = normalized_discounted_cumulative_gain
    CC = item_coverage = catalog_coverage
    UC = user_coverage
    ENT = shannon_entropy = exposure_entropy
    GINI = gini_index
    POP = ARP = average_popularity
    NOV = novelty
    PER = personalization
    ILD = intra_list_diversity
    UNEXP = unexpectedness
    SER = serendipity
