"""Calibration curves, binning conventions and proper scores."""

import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

from permetrics import CalibrationMetric


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_sklearn_binary_reference(strategy):
    truth = [0, 0, 1, 0, 1, 1, 1, 0]
    pred = [0, 0.125, 0.5, 0.5, 0.625, 0.75, 1, 0.5]
    metric = CalibrationMetric(truth, pred, n_bins=4, strategy=strategy)
    np.testing.assert_allclose(metric.calibration_curve(), calibration_curve(truth, pred, n_bins=4, strategy=strategy))
    assert metric.BS() == pytest.approx(brier_score_loss(truth, pred))
    assert metric.NLL() == pytest.approx(log_loss(truth, pred))


def test_reliability_decomposition():
    m = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    np.testing.assert_allclose(m.calibration_curve(return_counts=True), [[0.5, 1], [0.2, 0.8], [2, 2]])
    assert m.ECE() == pytest.approx(0.25)
    assert m.MCE() == pytest.approx(0.3)
    assert m.BIAS() == pytest.approx(-0.25)
    assert m.REL() == pytest.approx(0.065)
    assert m.RMSCE() == pytest.approx(np.sqrt(0.065))
    assert m.RES() == 0.0625
    assert m.UNC() == 0.1875
    assert m.BBS() == pytest.approx(0.19)
    assert m.BS() == pytest.approx(0.15)
    assert m.BSS() == pytest.approx(0.2)
    assert m.ACE() == pytest.approx(m.SCE())
    assert m.ECE(n_bins=1) == pytest.approx(abs(m.BIAS()))


def test_multiclass_top_label_and_all_classes():
    pred = np.array([[0.7, 0.1, 0.2], [0.2, 0.6, 0.2], [0.1, 0.1, 0.8]])
    truth = np.array([0, 2, 2])
    one_hot = np.eye(3)[truth]
    m = CalibrationMetric(truth, pred, n_bins=2)
    assert m.BS() == pytest.approx(np.square(pred - one_hot).sum() / 3)
    assert m.NLL() == pytest.approx(log_loss(truth, pred, labels=[0, 1, 2]))
    assert m.ECE() == pytest.approx(0.7 - 2 / 3)
    assert m.SCE() == pytest.approx(np.mean([m.ECE(y_true=y, y_pred=p) for y, p in zip(one_hot.T, pred.T)]))
    assert m.ACE(n_bins=4) == pytest.approx(np.abs(one_hot - pred).mean())
    assert m.ECE(one_hot) == m.ECE()
    with pytest.raises(ValueError):
        m.ECE(mode="positive")


def test_binary_matrix_and_ties():
    m = CalibrationMetric([0, 1], [0.5, 0.9])
    p = [[0.5, 0.5], [0.1, 0.9]]
    assert m.ECE(mode="top_label") == m.ECE(y_pred=p)
    assert m.ECE() == m.ECE(y_pred=p, mode="positive")
    assert m.BS(y_pred=p) == pytest.approx(2 * m.BS())
    assert np.isfinite(m.NLL(y_pred=[1, 0]))
    with pytest.raises(ValueError):
        m.BSS([0, 0])


@pytest.mark.parametrize("kwargs", [
    {"y_true": None}, {"y_true": [1, 2]}, {"y_pred": [1, -0.5]}, {"y_pred": [np.nan, 0.1]},
    {"y_pred": [[1, 1], [0, 0]]}, {"y_pred": [[1, 0], [0, 1]], "y_true": [0, 2]},
    {"mode": "bad"}, {"n_bins": True}, {"n_bins": 0}, {"strategy": "bad"},
])
def test_bad_inputs(kwargs):
    with pytest.raises(ValueError):
        CalibrationMetric(**{**dict(y_true=[0, 1], y_pred=[0, 1]), **kwargs}).ECE()
