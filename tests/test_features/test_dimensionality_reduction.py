"""Rank and distance preservation checks for embeddings."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kendalltau, spearmanr
from sklearn.manifold import trustworthiness

from permetrics import DimensionalityReductionMetric


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("distance", ["euclidean", "cityblock"])
def test_neighbors(k, distance):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(13, 5)), rng.normal(size=(13, 2))
    dx, dy = (squareform(pdist(v, distance)) for v in (x, y))
    metric = DimensionalityReductionMetric(x, y, metric=distance, k=k)
    assert metric.TW() == pytest.approx(DimensionalityReductionMetric(dx, dy, metric="precomputed").TW(k=k))
    if distance == "euclidean":
        assert metric.TW() == pytest.approx(trustworthiness(dx, y, n_neighbors=k, metric="precomputed"))
        assert metric.CT() == pytest.approx(trustworthiness(y, x, n_neighbors=k))
    assert DimensionalityReductionMetric(dx, y, metric="precomputed", embedding_metric=distance).CT(k=k) == metric.CT()
    a, b = [v.argsort(axis=1)[:, 1:] for v in (dx, dy)]
    expected = []
    for size in range(1, len(x) - 1):
        hits = np.array([len(set(i[:size]) & set(j[:size])) for i, j in zip(a, b)])
        q = hits.mean() / size
        expected.append((12 * q - size) / (12 - size))
        assert metric.RNX(k=size) == pytest.approx(expected[-1])
        assert metric.QNX(k=size) == pytest.approx(q)
        assert metric.LCMC(k=size) == pytest.approx(q - size / 12)
        assert metric.NJS(k=size) == pytest.approx(np.mean(hits / (2 * size - hits)))
    assert metric.AUC_RNX() == pytest.approx(np.average(expected, weights=1 / np.arange(1, 12)))
    matrix = metric.co_ranking_matrix()
    np.testing.assert_array_equal(matrix.sum(axis=0), np.full(12, 13))
    assert matrix[:k, :k].sum() == pytest.approx(metric.QNX() * 13 * k)


def test_distance_errors_and_correlations():
    metric = DimensionalityReductionMetric([[0], [1], [3]], [[0], [2], [3]])
    d, e = [1, 3, 2], [2, 3, 1]
    assert metric.RS() == 2
    assert metric.NS() == pytest.approx(np.sqrt(2 / 14))
    assert metric.SE() == pytest.approx(1.5 / 6)
    assert metric.DMAE() == pytest.approx(2 / 3)
    assert metric.DRMSE() == pytest.approx(np.sqrt(2 / 3))
    assert metric.PCC() == pytest.approx(0.5)
    assert metric.SCC() == pytest.approx(spearmanr(d, e).statistic)
    assert metric.KTAU() == pytest.approx(kendalltau(d, e).statistic)
    assert metric.RV() == pytest.approx(0.75)


def test_duplicates_are_ordered_by_index_excluding_self():
    x = [[0], [0], [0], [2]]
    metric = DimensionalityReductionMetric(x, x)
    np.testing.assert_array_equal(metric.co_ranking_matrix(), 4 * np.eye(3))
    assert metric.TW() == metric.CT() == metric.RNX() == metric.AUC_RNX() == 1
    assert metric.LCMC(k=1) == pytest.approx(2 / 3)
    assert metric.LCMC(k=3) == 0
    assert metric.SE() == 0
    assert metric.QNX(y_pred=[[0], [4], [0], [2]]) < 1


@pytest.mark.parametrize("method, params", [
    ("TW", {"k": 2}), ("CT", {"k": True}), ("QNX", {"k": 0}), ("RNX", {"k": 3}),
    ("NJS", {"k": 1.5}), ("SE", {"y_true": [[0]] * 4}), ("SCC", {"y_pred": [[2]] * 4}),
    ("RS", {"y_pred": [1, 2]}), ("RS", {"y_true": [[0], [1]]}), ("TW", {"y_pred": [[np.nan], [2]]}),
    ("AUC_RNX", {"y_true": [[1], [2]], "y_pred": [[0], [2]]}),
])
def test_invalid_embedding(method, params):
    with pytest.raises(ValueError):
        getattr(DimensionalityReductionMetric([[0], [1], [2], [3]], [[1], [4], [3], [9]]), method)(**params)


@pytest.mark.parametrize("data", [[[0, -1], [-1, 0]], [[0, 1], [2, 0]], [[1, 0], [0, 1]], [[0], [1]]])
def test_invalid_distances(data):
    with pytest.raises(ValueError):
        DimensionalityReductionMetric(data, data, metric="precomputed").TW()
    with pytest.raises(ValueError):
        DimensionalityReductionMetric([[1], [2]], [[1], [2]], metric=lambda x, y: -1).NS()
