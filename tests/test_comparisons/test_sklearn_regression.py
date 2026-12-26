#!/usr/bin/env python
# Created by "Thieu" at 18:21, 22/02/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
import pytest
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
    mean_pinball_loss,
    d2_pinball_score,
    root_mean_squared_log_error,
)

from permetrics import RegressionMetric


def is_close_enough(x1, x2, eps=1e-5):
    if abs(x1 - x2) <= eps:
        return True
    return False


@pytest.fixture(scope="module")  # scope: Call only 1 time at the beginning
def data():
    y_true = np.array([3, -0.5, 2, 7, 5, 3, 4, -3, 10])
    y_pred = np.array([2.5, 0.0, 2, 8, 5, 2, 3.5, -4, 9])
    rm = RegressionMetric(y_true=y_true, y_pred=y_pred)
    return y_true, y_pred, rm


def test_EVS(data):
    y_true, y_pred, rm = data
    res11 = rm.EVS()
    res12 = explained_variance_score(y_true, y_pred)
    assert is_close_enough(res11, res12)


def test_ME(data):
    y_true, y_pred, rm = data
    res11 = rm.ME()
    res12 = max_error(y_true, y_pred)
    assert is_close_enough(res11, res12)


def test_MAE(data):
    y_true, y_pred, rm = data
    res11 = rm.MAE()
    res12 = mean_absolute_error(y_true, y_pred)
    assert is_close_enough(res11, res12)


def test_MSE(data):
    y_true, y_pred, rm = data
    res11 = rm.MSE()
    res12 = mean_squared_error(y_true, y_pred)
    assert is_close_enough(res11, res12)


def test_MedAE(data):
    y_true, y_pred, rm = data
    res11 = rm.MedAE()
    res12 = median_absolute_error(y_true, y_pred)
    assert is_close_enough(res11, res12)


def test_R2(data):
    y_true, y_pred, rm = data
    res11 = rm.R2()
    res12 = r2_score(y_true, y_pred)
    assert is_close_enough(res11, res12)


def test_MAPE(data):
    y_true, y_pred, rm = data
    res11 = rm.MAPE()
    res12 = mean_absolute_percentage_error(y_true, y_pred)
    assert is_close_enough(res11, res12)


@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.5, 0.85, 1.0])
def test_quantile_losses_multi_output(alpha):
    y = np.array([[0, -2], [1, 0], [1, 4], [3, 5], [7, 6]])
    pred = np.array([[0, 0], [2, -1], [1, 6], [2, 4], [4, 7]])
    rm = RegressionMetric(y, pred)
    for metric, reference in [(rm.MPL, mean_pinball_loss), (rm.D2PS, d2_pinball_score)]:
        # Explicit uniform weights select empirical quantiles even in older sklearn releases.
        expected = reference(y, pred, alpha=alpha, sample_weight=np.ones(len(y)), multioutput="raw_values")
        np.testing.assert_allclose(metric(alpha=alpha), expected)
        assert metric(alpha=alpha, multi_output=[0.6, 0.4]) == pytest.approx(expected @ [0.6, 0.4])


def test_rmsle_multi_output():
    y = [[0, 4], [1, 3], [3, 5]]
    pred = [[0.5, 7], [1, 0], [4, 1]]
    rm = RegressionMetric(y, pred)
    expected = root_mean_squared_log_error(y, pred, multioutput="raw_values")
    np.testing.assert_allclose(rm.RMSLE(), expected)
    assert rm.RMSLE(multi_output=None) == pytest.approx(np.mean(expected))


def test_absolute_error_with_opposite_signs():
    np.testing.assert_allclose(RegressionMetric([1, -2, 3], [-1, -1, 5]).AE(), [2, 1, 2])


def test_sample_correlation_matches_numpy():
    y, pred = [1, 2, 4, 3], [1, 3, 5, 3]
    rm = RegressionMetric(y, pred)
    expected = np.corrcoef(y, pred)[0, 1]
    assert rm.COR(sample=False) == pytest.approx(expected)
    assert rm.COR(sample=True) == pytest.approx(expected)


def test_nrmse_scores_a_perfect_zero_column_on_its_own():
    y, pred = np.array([[0, 1], [0, 3]]), np.array([[0, 2], [0, 4]])
    np.testing.assert_allclose(RegressionMetric(y, pred).NRMSE(), [0, 0.5])
