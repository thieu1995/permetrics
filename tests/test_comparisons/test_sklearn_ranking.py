"""Independent ranking references, including ties at a cutoff."""

from itertools import combinations

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, dcg_score, ndcg_score, roc_auc_score

from permetrics import RankingMetric


@pytest.mark.parametrize("k", [None, 1, 2, 4, 10])
@pytest.mark.parametrize("gain", ["linear", "exponential"])
def test_gain_matches_sklearn_with_ties(k, gain):
    grades = np.array([[3, 0, 1, 2, 0], [1, 0, 1, 0, 3], [0, 0, 0, 0, 0]])
    scores = np.array([[1, 1, 0, 1, -2], [6, 3, 0, 4, 2], [3, 2, 1, 1, 3]])
    gains = grades if gain == "linear" else 2 ** grades - 1
    weights = np.array([3, 2, 1])
    metric = RankingMetric(grades, scores, multi_output=weights)
    for method, reference in [(metric.DCG, dcg_score), (metric.NDCG, ndcg_score)]:
        expected = reference(gains, scores, k=k, sample_weight=weights)
        assert method(k=k, gain=gain) == pytest.approx(expected)


def test_average_precision_on_distinct_scores():
    rng = np.random.default_rng(42)
    grades = rng.integers(0, 4, size=(20, 35))
    scores = rng.normal(size=grades.shape)
    metric = RankingMetric(grades, scores, relevance_threshold=2, multi_output="raw_values")
    expected = [average_precision_score(y >= 2, s) for y, s in zip(grades, scores)]
    np.testing.assert_allclose(metric.MAP(), expected)


def test_per_query_auc_and_spearman():
    rng = np.random.default_rng(71)
    grades = rng.integers(0, 4, size=(20, 35))
    scores = rng.integers(-2, 3, size=grades.shape)
    metric = RankingMetric(grades, scores, multi_output="raw_values")
    expected = [roc_auc_score(y >= 1, s) for y, s in zip(grades, scores)]
    np.testing.assert_allclose(metric.AUC(), expected)
    np.testing.assert_allclose(metric.SCC(), [spearmanr(y, s).statistic for y, s in zip(grades, scores)])


def test_pair_accuracy_and_tau_match_direct_pair_counts():
    rng = np.random.default_rng(115)
    for size in range(2, 32):
        grades = rng.integers(0, 5, size=size)
        scores = rng.integers(-3, 3, size=size)
        pairs = np.array([(grades[i] - grades[j], scores[i] - scores[j]) for i, j in combinations(range(size), 2)])
        comparable = np.count_nonzero(pairs[:, 0])
        distinct = np.count_nonzero(pairs[:, 1])
        signs = np.sign(pairs[:, 0] * pairs[:, 1])
        metric = RankingMetric(grades, scores)
        accuracy = np.count_nonzero(signs > 0) / comparable if comparable else 0
        tau = signs.sum() / np.sqrt(comparable * distinct) if comparable and distinct else 0
        assert metric.OPA() == pytest.approx(accuracy)
        assert metric.KTAU() == pytest.approx(tau)


def test_trec_reference_for_incomplete_results():
    # pytrec-eval-terrier 0.5.11, with the run {"x": 2.0, "b": 1.0}.
    # The unjudged "x" affects rank-based measures but is skipped by bpref.
    judgments = {"a": 3, "b": 1, "c": 0, "d": 2}
    metric = RankingMetric(judgments, ["x", "b"], input_format="items")
    expected = {"P": 1 / 3, "R": 1 / 3, "HR": 1, "MAP": 1 / 6, "NDCG": 0.13249650743056282}
    assert metric.get_metrics_by_dict({name: {"k": 3} for name in expected}) == pytest.approx(expected)
    full = {"RP": 1 / 3, "BPREF": 1 / 3, "MRR": 0.5, "IP": 0, "IAP": 2 / 11}
    assert metric.get_metrics_by_list_names(full) == pytest.approx(full)
