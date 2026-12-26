"""Cross-check weighted horizon and panel reductions against scikit-learn."""

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_pinball_loss

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # scikit-learn 1.3 on Python 3.8
    from functools import partial
    from sklearn.metrics import mean_squared_error

    root_mean_squared_error = partial(mean_squared_error, squared=False)

from permetrics import ForecastingMetric


@pytest.mark.parametrize("multi_output", ["raw_values", "uniform_average", [1, 4, 2]])
@pytest.mark.parametrize("weight", [None, [1, 0, 2, 3, 1]])
def test_point_forecasts(multi_output, weight):
    rng = np.random.default_rng(59)
    target, prediction, benchmark = rng.normal(size=(3, 5, 3))
    metric = ForecastingMetric(target, prediction, y_benchmark=benchmark, horizon_weight=weight)
    for name, function in [("MAE", mean_absolute_error), ("RMSE", root_mean_squared_error)]:
        expected = function(target, prediction, sample_weight=weight, multioutput=multi_output)
        np.testing.assert_allclose(getattr(metric, name)(multi_output=multi_output), expected)
        numerator = function(target, prediction, sample_weight=weight, multioutput="raw_values")
        denominator = function(target, benchmark, sample_weight=weight, multioutput="raw_values")
        np.testing.assert_allclose(getattr(metric, "R" + name)(), numerator / denominator)


@pytest.mark.parametrize("m", [1, 4, 12])
def test_seasonal_forecasts(m):
    rng = np.random.default_rng(84)
    train = rng.normal(size=(30, 2))
    target, prediction = rng.normal(size=(2, 7, 2))
    metric = ForecastingMetric(target, prediction, y_train=train, m=m)
    for name, function in [("MASE", mean_absolute_error), ("RMSSE", root_mean_squared_error)]:
        naive = function(train[m:], train[:-m], multioutput="raw_values")
        error = function(target, prediction, multioutput="raw_values")
        np.testing.assert_allclose(getattr(metric, name)(), error / naive)


def test_weighted_pinball_grid():
    rng = np.random.default_rng(123)
    target = rng.normal(size=(4, 2))
    grid = np.sort(rng.normal(size=(4, 2, 5)), axis=-1)
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    weight = [3, 1, 0, 2]
    metric = ForecastingMetric(target, grid, quantiles=levels, horizon_weight=weight)
    losses = []
    for idx, level in enumerate(levels):
        prediction = grid[..., idx]
        expected = mean_pinball_loss(target, prediction, alpha=level, sample_weight=weight, multioutput="raw_values")
        np.testing.assert_allclose(metric.MPL(y_pred=prediction, alpha=level), expected)
        losses.append(expected)
    mean_loss = np.mean(losses, axis=0)
    np.testing.assert_allclose(metric.MQL(), mean_loss)
    np.testing.assert_allclose(metric.WIS(), 2 * mean_loss)
    np.testing.assert_allclose(metric.MWQL(), 2 * mean_loss / np.average(abs(target), axis=0, weights=weight))
