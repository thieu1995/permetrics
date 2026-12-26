"""Known rankings, list exposure and historical popularity."""

import numpy as np
import pytest

from permetrics import RankingMetric, RecommendationMetric


TRUTH = [["a", "c"], ["b"]]
LISTS = [["a", "b"], ["b", "c"]]


@pytest.mark.parametrize("name", ["P", "R", "HR", "MAP", "F1", "MRR", "NDCG"])
def test_ranking_contract(name):
    ranked = RankingMetric(TRUTH, LISTS, input_format="items")
    metric = RecommendationMetric([set(row) for row in TRUTH], LISTS)
    for k in (1, 2, 4, None):
        assert getattr(metric, name)(k=k) == pytest.approx(getattr(ranked, name)(k=k))
    assert metric.P() == 0.5
    assert metric.R() == 0.75
    assert metric.MAP(k=1, denominator="min") == 1
    assert metric.NDCG(k=1) == 1


def test_catalog_statistics():
    metric = RecommendationMetric(y_pred=LISTS, catalog=["a", "b", "c", "d"])
    assert metric.CC() == 0.75
    assert metric.CC(k=1) == 0.5
    assert metric.ENT() == 1.5
    assert metric.GINI() == 0.375
    assert metric.PER() == pytest.approx(2 / 3)
    assert metric.UC([[], ["b"]]) == 0.5
    assert metric.PER([[], []]) == 0
    assert metric.ENT([[]]) == metric.GINI([[]]) == 0


def test_user_scores():
    features = {"a": [1, 0], "b": [0, 1], "c": [0, 1]}
    metric = RecommendationMetric(TRUTH, LISTS, popularity={"a": 2, "b": 1, "c": 1}, item_features=features, baseline=[["b"], ["a", "c"]])
    assert metric.POP() == 1.25
    assert metric.NOV() == 1.75
    assert metric.ILD() == 0.5
    assert metric.ILD(k=1) == metric.ILD([[]]) == 0
    assert metric.ILD(multi_output=[3, 1]) == 0.75
    assert metric.UNEXP() == metric.SER() == 0.5
    assert metric.SER(baseline=[[], []]) == 0.5
    assert metric.UNEXP(baseline=[[], []]) == 1
    assert metric.SER([[], []], [[], []]) == 0
    assert np.isinf(metric.NOV(popularity={"a": 0, "b": 1, "c": 1}))
    assert RecommendationMetric(["x"], ["x", "z"]).P(k=3) == pytest.approx(1 / 3)


@pytest.mark.parametrize("key, args", [
    ("P", {"y_pred": [["x", "x"], []]}), ("R", {"y_true": [1]}), ("P", {"k": 0}),
    ("SER", {"baseline": [[]]}), ("CC", {"catalog": []}), ("CC", {"catalog": ["a", "b"]}),
    ("ILD", {}), ("ILD", {"item_features": {"a": [0], "b": [1], "c": [1]}}),
    ("POP", {}), ("NOV", {"popularity": {"a": 1}}), ("NOV", {"popularity": {"a": -1}}),
    ("PER", {"y_pred": [1, 2]}), ("UC", {"y_pred": {"a", "b"}}), ("P", {"y_true": [[1.0], []]}),
])
def test_invalid_lists(key, args):
    with pytest.raises(ValueError):
        getattr(RecommendationMetric(TRUTH, LISTS), key)(**args)
