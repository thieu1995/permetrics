"""Public aliases and common Evaluator contract for the five additional task families."""

import numpy as np
import pytest

from permetrics import (
    AssociationRuleMetric, DimensionalityReductionMetric, DistributionMetric,
    Evaluator, FeatureSelectionMetric, SegmentationMetric,
)


CASES = [
    (DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]]), 16),
    (AssociationRuleMetric.from_counts(3, 1, 2, 4), 21),
    (SegmentationMetric([[0, 1], [1, 0]], [[1, 1], [1, 0]]), 19),
    (DistributionMetric([2, 1, 1], [1, 1, 2]), 21),
    (FeatureSelectionMetric([1, 1, 0], [[1, 0, 1], [1, 1, 0]]), 21),
]


@pytest.mark.parametrize("evaluator, count", CASES)
def test_evaluator_api(evaluator, count, capsys):
    assert isinstance(evaluator, Evaluator)
    support = evaluator.get_support("all", verbose=False)
    assert len(support) == count
    names = list(support)
    assert evaluator.get_support(names[0]) == support[names[0]]
    assert names[0] in capsys.readouterr().out
    with pytest.raises(ValueError, match="missing"):
        evaluator.get_support("missing")
    by_name = evaluator.get_metrics_by_list_names(names)
    assert evaluator.get_metrics_by_dict(dict.fromkeys(names)) == pytest.approx(by_name)
    assert len({getattr(evaluator, key).__name__ for key in names}) == count


@pytest.mark.parametrize("evaluator, key", [
    pytest.param(evaluator, key, id=f"{type(evaluator).__name__}-{key}")
    for evaluator, _ in CASES for key in evaluator.SUPPORT
])
def test_short_and_full_names(evaluator, key):
    method = getattr(evaluator, key)
    score = method()
    assert np.isfinite(score)
    assert set(evaluator.get_support(key, verbose=False)) == {"type", "range", "best"}
    assert evaluator.get_metric_by_name(method.__name__)[method.__name__] == pytest.approx(score)
    assert getattr(type(evaluator)(), key)(**_inputs(evaluator, key)) == pytest.approx(score)


def _inputs(evaluator, key):
    kwargs = {"y_pred": evaluator.y_pred}
    if isinstance(evaluator, AssociationRuleMetric):
        kwargs["sample_weight"] = evaluator.sample_weight
    if isinstance(evaluator, FeatureSelectionMetric) and key in ("NFS", "SR", "NS", "KI", "LS", "JS", "DS", "OS", "HS", "PSS"):
        return kwargs
    return dict(y_true=evaluator.y_true, **kwargs)
