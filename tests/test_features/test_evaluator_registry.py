"""Exercise every alias, public import and generic dispatch path for the new evaluators."""

import numpy as np
import pytest

import permetrics
from permetrics import (
    RecommendationMetric, ObjectDetectionMetric, SurvivalAnalysisMetric, FairnessMetric,
    CalibrationMetric, ImageQualityMetric, TextGenerationMetric, SignalMetric, ReinforcementMetric,
)


def test_public_evaluator_registry():
    for name in permetrics.__all__:
        evaluator = getattr(permetrics, name)
        if not isinstance(evaluator, type):
            continue
        assert issubclass(evaluator, permetrics.Evaluator)
        for key in evaluator.get_support("all", verbose=False):
            assert callable(getattr(evaluator, key)), (name, key)


def test_hyphenated_roc_auc_alias():
    evaluator = permetrics.ClassificationMetric([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert evaluator.get_metric_by_name("ROC-AUC") == {"ROC-AUC": 0.75}
    assert evaluator.get_metrics_by_list_names(["ROC-AUC", "AUC"]) == {"ROC-AUC": 0.75, "AUC": 0.75}
    assert evaluator.get_metrics_by_dict({"ROC-AUC": {}}) == {"ROC-AUC": evaluator.ROC()}


def recommendation_example():
    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    return metric


def object_detection_example():
    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    return metric


def survival_analysis_example():
    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    return metric


def fairness_example():
    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    return metric


def calibration_example():
    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    return metric


def image_quality_example():
    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    return metric


def text_generation_example():
    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    return metric


def signal_example():
    return SignalMetric([1, 0, 2, 1, -1, 2, -1, -2], [0.8, 0.2, 2, 1, -0.5, 2, -1, -1], baseline=[1, 1, 1, 0, 0, 1, -1, -2])


def reinforcement_example():
    return ReinforcementMetric(
        [[1, 2], [3, 4]], gamma=0.5, successes=[0, 1], scores=[[1, 2], [3, 4]],
        lower=0, upper=4, baseline=[[1, 3]], behavior_probs=[[0.5, 1], [1, 1]], target_probs=[[1, 0.5], [0.5, 1]],
    )


@pytest.mark.parametrize("example", [
    recommendation_example, object_detection_example, survival_analysis_example, fairness_example,
    calibration_example, image_quality_example, text_generation_example, signal_example, reinforcement_example,
])
def test_dispatch_and_metadata(example):
    metric = example()
    registry = metric.get_support("all", verbose=False)
    by_list = metric.get_metrics_by_list_names(list(registry))
    by_dict = metric.get_metrics_by_dict(dict.fromkeys(registry))
    assert by_list.keys() == by_dict.keys() == registry.keys()
    for name, metadata in registry.items():
        assert metadata == metric.get_support(name, verbose=False)
        assert metadata.keys() == {"type", "range", "best"}
        alias = getattr(metric, name)
        long_name = alias.__name__
        assert long_name != name
        expected = getattr(metric, long_name)()
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(by_list[name], expected)
        np.testing.assert_allclose(by_dict[name], expected)
        np.testing.assert_allclose(metric.get_metric_by_name(name)[name], expected)
