"""Known feature recovery, subset identity and chance-corrected stability."""

from itertools import combinations

import numpy as np
import pytest
from sklearn import metrics

from permetrics import FeatureSelectionMetric


ROWS = [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]]


def test_named_features_with_unused_candidate():
    metric = FeatureSelectionMetric.from_subsets(
        [{"x", "y"}, {"x", "z"}, {"x", "y"}], features=["x", "y", "z", "unused"], relevant={"x", "y"}
    )
    assert metric.features == ["x", "y", "z", "unused"]
    np.testing.assert_allclose(metric.selection_frequency(), [1, 2 / 3, 1 / 3, 0])
    expected = {"PS": 5 / 6, "RS": 5 / 6, "F1S": 5 / 6, "FBS": 5 / 6, "JSI": 7 / 9,
                "FDR": 1 / 6, "FPR": 1 / 6, "FNR": 1 / 6, "HML": 1 / 6, "EMR": 2 / 3,
                "MCC": 2 / 3, "NFS": 2, "SR": 0.5, "NS": 1 / 3, "KI": 1 / 3, "LS": 1 / 6,
                "JS": 5 / 9, "DS": 2 / 3, "OS": 2 / 3, "HS": 2 / 3, "PSS": 1 / 3}
    assert metric.get_metrics_by_list_names(list(expected)) == pytest.approx(expected)
    assert metric.F1S(multi_output=[0, 1, 0]) == 0.5
    np.testing.assert_allclose(metric.JSI(multi_output="raw_values"), [1, 1 / 3, 1])


@pytest.mark.parametrize("shared", [True, False])
def test_recovery_against_sklearn(shared):
    rng = np.random.default_rng(815)
    selected, target = rng.integers(0, 2, (2, 8, 24))
    if shared:
        target[:] = target[0]
    metric = FeatureSelectionMetric(target[0] if shared else target, selected, multi_output="raw_values")
    for key, function in [("PS", metrics.precision_score), ("RS", metrics.recall_score), ("F1S", metrics.f1_score),
                          ("MCC", metrics.matthews_corrcoef), ("JSI", metrics.jaccard_score), ("HML", metrics.hamming_loss)]:
        expected = [function(a, b) for a, b in zip(target, selected)]
        np.testing.assert_allclose(getattr(metric, key)(), expected)
    expected = [metrics.fbeta_score(a, b, beta=2) for a, b in zip(target, selected)]
    np.testing.assert_allclose(metric.FBS(beta=2), expected)


def test_variable_cardinality_and_reference_free_stability():
    rows = np.array([[1, 0, 0, 0, 1], [1, 1, 1, 0, 1], [0, 0, 1, 0, 0]])
    metric = FeatureSelectionMetric(y_pred=rows)
    rate = rows.mean()
    assert metric.NS() == pytest.approx(1 - np.var(rows, axis=0, ddof=1).mean() / (rate * (1 - rate)))
    assert metric.PSS() == pytest.approx(np.mean([np.corrcoef(a, b)[0, 1] for a, b in combinations(rows, 2)]))
    assert metric.JS() == pytest.approx(np.mean([metrics.jaccard_score(a, b) for a, b in combinations(rows, 2)]))
    assert metric.LS() == pytest.approx((0.4 - 0.4 + 0.2) / 3)
    np.testing.assert_array_equal(metric.NFS(multi_output="raw_values"), [2, 4, 1])
    assert metric.NS(ROWS) == pytest.approx(metric.KI(ROWS))
    with pytest.raises(ValueError, match="equal"):
        metric.KI()
    with pytest.raises(ValueError, match="y_true"):
        metric.PS()


@pytest.mark.parametrize("constant", [0, 1])
def test_constant_membership_and_complementary_subsets(constant):
    metric = FeatureSelectionMetric(y_pred=np.full((3, 5), constant))
    for name in ("NS", "KI", "LS", "JS", "DS", "OS", "HS", "PSS"):
        assert getattr(metric, name)() == 1
    opposite = [[0, 1], [1, 0]]
    assert metric.NS(opposite) == metric.KI(opposite) == metric.PSS(opposite) == -1
    assert metric.PSS([[0, 0], [0, 1]]) == 0
    assert metric.RS([0] * 5) == 0
    assert FeatureSelectionMetric([0, 0], [0, 0], zero_division=1).PS() == 1


@pytest.mark.parametrize("subsets, features", [
    ([], ["x"]), ([["x"]], []), ([["x"]], ["x", "x"]), ([["x"]], ["y"]),
    ([["x", "x"]], ["x"]), (["x"], ["x"]), ([["x"]], {"x"}),
])
def test_invalid_feature_ids(subsets, features):
    with pytest.raises(ValueError):
        FeatureSelectionMetric.from_subsets(subsets, features=features)


@pytest.mark.parametrize("rows", [[[2]], [], [np.nan], [[[0, 1]]], ["x"]])
def test_invalid_selections(rows):
    with pytest.raises(ValueError):
        FeatureSelectionMetric(y_pred=rows).NS()


def test_invalid_dimensions_and_options():
    with pytest.raises(ValueError):
        FeatureSelectionMetric(y_pred=[0, 1]).NS()
    with pytest.raises(ValueError):
        FeatureSelectionMetric([1], ROWS).HML()
    with pytest.raises(ValueError):
        FeatureSelectionMetric(ROWS[:2], ROWS).PS()
    with pytest.raises(ValueError):
        FeatureSelectionMetric(zero_division=2)
