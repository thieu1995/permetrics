"""Cross-check binary, ranking and threshold selection metrics against scikit-learn."""

import numpy as np
import pytest
from sklearn import metrics

from permetrics import AnomalyDetectionMetric


@pytest.mark.parametrize("threshold", [-1.5, 0, 1.5])
@pytest.mark.parametrize("higher", [True, False])
def test_point_scores(threshold, higher):
    rng = np.random.default_rng(42)
    target = rng.binomial(1, 0.12, size=300)
    scores = rng.normal(size=300).round(1)
    metric = AnomalyDetectionMetric(target, scores, threshold=threshold, higher_is_anomaly=higher)
    predicted = scores >= threshold if higher else scores <= threshold
    expected = {
        "AS": metrics.accuracy_score(target, predicted),
        "PS": metrics.precision_score(target, predicted),
        "RS": metrics.recall_score(target, predicted),
        "F1S": metrics.f1_score(target, predicted),
        "SS": metrics.recall_score(target, predicted, pos_label=0),
        "BAS": metrics.balanced_accuracy_score(target, predicted),
        "MCC": metrics.matthews_corrcoef(target, predicted),
        "JSI": metrics.jaccard_score(target, predicted),
    }
    expected["FPR"] = 1 - expected["SS"]
    expected["FNR"] = 1 - expected["RS"]
    expected["GMS"] = np.sqrt(expected["SS"] * expected["RS"])
    assert metric.get_metrics_by_list_names(list(expected)) == pytest.approx(expected)
    np.testing.assert_array_equal(metric.CM(), metrics.confusion_matrix(target, predicted))
    assert metric.FBS(beta=2.5) == pytest.approx(metrics.fbeta_score(target, predicted, beta=2.5))


@pytest.mark.parametrize("limit", [0.01, 0.1, 0.5, 0.93, 1.0])
@pytest.mark.parametrize("higher", [True, False])
def test_score_curves_with_ties(limit, higher):
    rng = np.random.default_rng(177)
    target = rng.binomial(1, 0.15, size=150)
    scores = rng.integers(-10, 10, size=150)
    metric = AnomalyDetectionMetric(target, scores, higher_is_anomaly=higher)
    severity = scores if higher else -scores
    precision, recall, _ = metrics.precision_recall_curve(target, severity)
    assert metric.AUC() == pytest.approx(metrics.roc_auc_score(target, severity))
    assert metric.PAUC(max_fpr=limit) == pytest.approx(metrics.roc_auc_score(target, severity, max_fpr=limit))
    assert metric.APS() == pytest.approx(metrics.average_precision_score(target, severity))
    assert metric.PRAUC() == pytest.approx(metrics.auc(recall, precision))
    expected = max(metrics.f1_score(target, severity >= t) for t in np.unique(severity))
    assert metric.BF1() == pytest.approx(expected)
    assert metric.F1S(threshold=metric.best_f1_threshold()) == pytest.approx(expected)
