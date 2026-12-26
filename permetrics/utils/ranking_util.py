"""Input handling and per-query calculations for ranking metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import kendalltau, rankdata


@dataclass(frozen=True)
class RankedQuery:
    """Grades in result order, scores, and the full pool used for recall and ideal gain."""

    grades: np.ndarray
    scores: np.ndarray
    pool: np.ndarray
    judged: np.ndarray | None = None


def _rows(data, name):
    """Keep ragged rows separate and preserve the original numeric score dtype."""
    if isinstance(data, Mapping):
        return [data]
    if not isinstance(data, (list, tuple, np.ndarray)) or (isinstance(data, np.ndarray) and data.ndim == 0):
        raise ValueError(f"{name} must be a vector or a sequence of query rows.")
    if len(data) and isinstance(data[0], (list, tuple, np.ndarray, Mapping)):
        return data
    return [data]


def _numeric_row(row, name):
    values = np.asarray(row)
    if values.ndim != 1 or not values.size:
        raise ValueError(f"Each {name} row must be a non-empty vector.")
    if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numbers.")
    return values


def _score_query(target, prediction):
    grades = _numeric_row(target, "y_true")
    scores = _numeric_row(prediction, "y_pred")
    if grades.size != scores.size:
        raise ValueError("y_true and y_pred must contain the same number of items per query.")
    if np.any(grades < 0):
        raise ValueError("Relevance grades must be non-negative.")
    # Complement integer scores to reverse the order without overflow or loss of precision.
    order = np.argsort(~scores if scores.dtype.kind in "biu" else -scores, kind="stable")
    ranked = grades[order]
    return RankedQuery(ranked, scores[order], ranked)


def _identifiers(row, name):
    if not isinstance(row, (list, tuple, np.ndarray)) or (isinstance(row, np.ndarray) and row.ndim != 1):
        raise ValueError(f"Each {name} row must contain item identifiers.")
    for item in row:
        if not isinstance(item, (str, int, np.integer)) or isinstance(item, bool):
            raise ValueError("Item identifiers must be strings or integers.")
    if len(set(row)) != len(row):
        raise ValueError(f"Duplicate item in {name}.")


def _item_query(target, prediction):
    _identifiers(prediction, "y_pred")
    if isinstance(target, Mapping):
        _identifiers(list(target), "y_true")
        if target and np.any(_numeric_row(list(target.values()), "y_true") < 0):
            raise ValueError("Relevance grades must be non-negative.")
        judgments = target
        judged = np.array([item in judgments for item in prediction], dtype=bool)
    else:
        _identifiers(target, "y_true")
        judgments = dict.fromkeys(target, 1)
        judged = None
    grades = np.array([judgments.get(item, 0) for item in prediction])
    # Missed items affect the ideal ranking and recall, never the positions of hits.
    retrieved = set(prediction)
    missing = [item for item in judgments if item not in retrieved]
    pool = np.concatenate((grades, [judgments[item] for item in missing])) if missing else grades
    return RankedQuery(grades, np.arange(len(grades), 0, -1), pool, judged)


def format_ranking_data(y_true, y_pred, input_format):
    """Build one independent ranking per query from aligned scores or ranked IDs."""
    targets, predictions = _rows(y_true, "y_true"), _rows(y_pred, "y_pred")
    if len(targets) != len(predictions):
        raise ValueError("y_true and y_pred must contain the same number of queries.")
    if input_format not in ("scores", "items"):
        raise ValueError("input_format must be 'scores' or 'items'.")
    build = _score_query if input_format == "scores" else _item_query
    return [build(t, p) for t, p in zip(targets, predictions)]


def check_cutoff(k):
    """Validate a one-based cutoff, with None denoting the full result list."""
    if k is None:
        return None
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer or None.")
    return int(k)


def check_number(value, name):
    """Check a real scalar parameter before using it in vector arithmetic."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def aggregate(values, multi_output, force_finite, finite_value):
    """Apply the undefined-score policy before macro or weighted averaging."""
    results = np.asarray(values, dtype=float)
    if not isinstance(force_finite, (bool, np.bool_)):
        raise ValueError("force_finite must be a boolean.")
    if force_finite:
        results = np.where(np.isfinite(results), results, check_number(finite_value, "finite_value"))
    if isinstance(multi_output, (tuple, list, np.ndarray)):
        weights = _numeric_row(multi_output, "query weights").astype(float)
        if weights.size != results.size or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("Provide one non-negative weight per query with at least one positive weight.")
        keep = weights > 0
        return float(np.average(results[keep], weights=weights[keep] / weights.max()))
    if multi_output == "raw_values":
        return results
    if multi_output not in ("uniform_average", None):
        raise ValueError("multi_output must be 'uniform_average', 'raw_values' or query weights.")
    return float(np.mean(results))


@dataclass(frozen=True)
class BinaryRanking:
    """Binary results at the cutoff and the total relevant count before truncation."""

    hits: np.ndarray
    total: int
    depth: int

    @property
    def positions(self):
        """One-based positions of the retrieved relevant items."""
        return np.flatnonzero(self.hits) + 1

    def precision_recall(self):
        """Precision and recall at each hit, in rank order."""
        ranks = self.positions
        found = np.arange(1, ranks.size + 1)
        return found / ranks, found / self.total


def binary_ranking(query, k, threshold):
    """Threshold grades and retain missed relevant items in the denominator."""
    total = int(np.count_nonzero(query.pool >= threshold))
    return BinaryRanking(query.grades[:k] >= threshold, total, len(query.grades) if k is None else k)


def average_precision(ranking, denominator):
    """Sum precisions at hits, with TREC or truncated-list normalization."""
    if not ranking.total:
        return np.nan
    precision, _ = ranking.precision_recall()
    normalizer = ranking.total if denominator == "total" else min(ranking.total, ranking.depth)
    return precision.sum() / normalizer if normalizer else 0.0


def interpolated_precision(ranking, levels):
    """Mean of the best precision at or beyond each requested recall level."""
    if not ranking.total:
        return np.nan
    precision, recall = ranking.precision_recall()
    return np.mean([precision[recall >= level].max(initial=0.0) for level in levels])


def reciprocal_rank(ranking):
    """Reciprocal of the first matching position, or zero for a miss."""
    return 1.0 / (np.argmax(ranking.hits) + 1) if ranking.hits.any() else 0.0


def binary_preference(query, threshold):
    """TREC bpref using only judged results when explicit judgments are available."""
    relevant = int(np.count_nonzero(query.pool >= threshold))
    if not relevant:
        return np.nan
    grades = query.grades if query.judged is None else query.grades[query.judged]
    hits = grades >= threshold
    unjudged = 0 if query.judged is None else np.count_nonzero(~query.judged)
    nonrelevant = query.pool.size - unjudged - relevant
    if not nonrelevant:
        return hits.sum() / relevant
    before = np.cumsum(~hits)[hits]
    return np.sum(1 - np.minimum(before, relevant) / min(nonrelevant, relevant)) / relevant


def rank_biased_precision(ranking, p):
    """Finite-depth RBP with zero credit for the unseen tail."""
    return (1 - p) * np.sum(p ** (ranking.positions - 1))


def _tie_averaged(values, scores):
    """Replace each tied group by its mean before applying a cutoff or discount."""
    if len(scores) < 2:
        return values
    starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    if starts.size == scores.size:
        return values
    sizes = np.diff(np.r_[starts, scores.size])
    return np.repeat(np.add.reduceat(values, starts) / sizes, sizes)


def cumulative_gain(query, k, gain, ignore_ties, discount=False, normalize=False):
    """Sum gains in result order, optionally discounted and normalized by ideal DCG."""
    # A common scale cancels in nDCG. Scale before summing large gains or tied groups.
    scale = float(query.pool.max(initial=0)) if normalize else 0.0

    def gains(grades):
        values = grades.astype(float)
        if gain == "linear":
            return values / scale if scale else values
        # Equivalent to (2**grade - 1) / 2**scale, also accurate for small grades.
        return np.exp2(values - scale) * -np.expm1(-values * np.log(2.0))

    def total(values):
        if not discount:
            return values.sum()
        return np.sum(values / np.log2(np.arange(2, values.size + 2)))

    try:
        with np.errstate(over="raise"):
            ranked = gains(query.grades)
            if not ignore_ties:
                ranked = _tie_averaged(ranked, query.scores)
            actual = total(ranked[:k])
    except FloatingPointError as exc:
        raise ValueError("The requested gain exceeds the floating-point range.") from exc
    if not normalize:
        return actual
    ideal = total(gains(np.sort(query.pool)[::-1][:k]))
    return np.clip(actual / ideal, 0.0, 1.0) if ideal else np.nan


def expected_reciprocal_rank(query, k, max_grade):
    """Cascade model with satisfaction probability (2**grade - 1) / 2**max_grade."""
    grades = query.grades[:k].astype(float)
    if not grades.size:
        return 0.0
    stop = np.exp2(grades - max_grade) * -np.expm1(-grades * np.log(2.0))
    reach = np.cumprod(np.r_[1.0, 1.0 - stop[:-1]])
    return np.sum(reach * stop / np.arange(1, grades.size + 1))


def average_relevance_position(query):
    """Relevance-weighted mean rank with midranks for equal model scores."""
    grades = query.grades.astype(float)
    if not grades.any():
        return np.nan
    positions = _tie_averaged(np.arange(1.0, grades.size + 1), query.scores)
    return np.average(positions, weights=grades / grades.max())


def roc_auc(query, threshold):
    """Probability a positive outranks a negative, giving half credit for ties."""
    hits = query.grades >= threshold
    positives = int(hits.sum())
    negatives = hits.size - positives
    if not positives or not negatives:
        return np.nan
    return (rankdata(query.scores)[hits].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def _constant(values):
    return np.all(values == values[0])


def spearman_correlation(query):
    """Pearson correlation of average ranks, undefined for constant input."""
    if _constant(query.grades) or _constant(query.scores):
        return np.nan
    return np.corrcoef(rankdata(query.grades), rankdata(query.scores))[0, 1]


def kendall_tau(query):
    """Kendall's tau-b with ties in either sequence."""
    if _constant(query.grades) or _constant(query.scores):
        return np.nan
    return kendalltau(query.grades, query.scores).statistic


def _ties(values):
    counts = np.unique(values, axis=0, return_counts=True)[1]
    return int(np.sum(counts * (counts - 1) // 2))


def ordered_pair_accuracy(query):
    """Recover strictly concordant pairs from tau-b in O(n log n) time."""
    if _constant(query.grades):
        return np.nan
    if _constant(query.scores):
        return 0.0
    n = len(query.grades)
    pairs = n * (n - 1) // 2
    comparable = pairs - _ties(query.grades)
    score_ties = _ties(query.scores)
    # Rank codes keep large integer scores intact even when grades are floats.
    joint = np.column_stack((rankdata(query.grades, method="dense"), rankdata(query.scores, method="dense")))
    strict = comparable - score_ties + _ties(joint)
    # strict = concordant + discordant, tau-b supplies their difference.
    difference = kendall_tau(query) * np.sqrt(float(comparable) * (pairs - score_ties))
    return round((strict + difference) / 2) / comparable
