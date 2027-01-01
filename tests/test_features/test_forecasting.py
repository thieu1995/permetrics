"""Forecast accuracy, train/test separation, score identities and validation."""

import numpy as np
import pytest
from scipy.stats import foldnorm, norm

from permetrics import Evaluator, ForecastingMetric


POINT = ForecastingMetric([2, 6], [3, 4], y_train=[0, 2, 4], y_benchmark=[4, 2],
                          lower=[1, 2], upper=[5, 5], sigma=1)
QUANTILES = {"y_pred": [[1, 3, 5], [2, 4, 5]], "quantiles": [0.25, 0.5, 0.75]}
MEMBERS = {"y_pred": [[1, 3], [3, 5]]}
# Two forecast errors of magnitude 1 and 2. Seasonal differences are both 2.
CASES = {
    "MAE": ({}, 1.5), "RMSE": ({}, np.sqrt(2.5)), "WAPE": ({}, 3 / 8),
    "SMAPE": ({}, 40), "MDA": ({}, 1), "MASE": ({}, 0.75),
    "MSSE": ({}, 2.5 / 4), "RMSSE": ({}, np.sqrt(2.5) / 2),
    "WRMSSE": ({}, np.sqrt(2.5) / 2), "RMAE": ({}, 0.5), "RRMSE": ({}, 0.5),
    "MSESS": ({}, 0.75), "OWA": ({}, 0.49), "MPL": ({"alpha": 0.25}, 0.625),
    "MQL": (QUANTILES, 17 / 24), "MWQL": (QUANTILES, 17 / 48),
    "QCE": (QUANTILES, 1 / 6), "WIS": (QUANTILES, 17 / 12),
    "PICP": ({}, 0.5), "MPIW": ({}, 3.5), "PINAW": ({}, 3.5 / 4),
    "ACE": ({"alpha": 0.2}, -0.3), "IS": ({"alpha": 0.5}, 5.5),
    "MSIS": ({"alpha": 0.5}, 2.75), "CRPS": (MEMBERS, 1),
    "CRPSS": ({**MEMBERS, "y_benchmark": [[4], [2]]}, 2 / 3),
    "GCRPS": ({"sigma": 0}, 1.5), "NLL": ({}, 0.5 * (np.log(2 * np.pi) + 2.5)),
    "ES": (MEMBERS, 1), "VS": ({"y_true": [[1, 3]], "y_pred": [[[1, 2], [2, 3]]], "p": 1}, 2),
}


@pytest.mark.parametrize("name", CASES)
def test_forecast_metric(name):
    parameters, expected = CASES[name]
    method = getattr(POINT, name)
    assert method(**parameters) == pytest.approx(expected)
    assert POINT.get_metric_by_name(method.__name__, parameters)[method.__name__] == pytest.approx(expected)
    assert set(POINT.get_support(name, verbose=False)) == {"type", "range", "best"}


def test_registry_and_evaluator_api(capsys):
    assert isinstance(POINT, Evaluator)
    assert set(POINT.get_support("all", verbose=False)) == set(CASES)
    assert POINT.get_support("MASE")["type"] == "min"
    assert "MASE" in capsys.readouterr().out
    with pytest.raises(ValueError):
        POINT.get_support("missing")
    params = {name: args or None for name, (args, _) in CASES.items()}
    expected = {name: score for name, (_, score) in CASES.items()}
    assert POINT.get_metrics_by_dict(params) == pytest.approx(expected)
    assert POINT.get_metrics_by_list_names(list(params), list(params.values())) == pytest.approx(expected)
    assert POINT.get_metrics_by_list_names(["MAE", "MASE"]) == {"MAE": 1.5, "MASE": 0.75}


def test_training_scale_is_independent_of_future_and_horizon_weight():
    metric = ForecastingMetric([5, 6], [4, 8], y_train=[1, 3, 4, 7], m=2, horizon_weight=[1, 3])
    # Lag-2 differences are 3 and 4, regardless of shifts in the evaluation window.
    assert metric.MASE() == pytest.approx(0.5)
    assert metric.MASE(y_true=[105, -204], y_pred=[104, -202]) == pytest.approx(0.5)
    assert metric.MSSE() == pytest.approx(3.25 / 12.5)
    assert metric.RMSSE(m=np.uint64(1)) == pytest.approx(np.sqrt(3.25 * 3 / 14))
    assert metric.MASE(y_train=[0, 1], m=1, horizon_weight=[1, 0]) == 1
    assert metric.MASE() == pytest.approx(0.5)


def test_single_step_and_weighted_panel():
    metric = ForecastingMetric([[2, 5]], [[3, 7]], y_train=[[1, 0], [2, 4]])
    true, pred, count = metric.get_processed_data()
    assert true.shape == pred.shape == (1, 2) and count == 2
    np.testing.assert_allclose(metric.RMSSE(), [1, 0.5])
    assert metric.RMSSE(multi_output="uniform_average") == 0.75
    assert metric.RMSSE(multi_output=[3, 1]) == pytest.approx(0.875)
    assert metric.WRMSSE(series_weight=[6, 2]) == pytest.approx(0.875)
    assert ForecastingMetric().MASE([10], [[9]], y_train=[3, 5]) == 0.5


def test_m5_first_sale_and_zero_demand_after_launch():
    train = [[0, 2], [0, 0], [2, 0], [4, 6]]
    metric = ForecastingMetric([[1, 2]], [[3, 1]], y_train=train)
    scores = [1, np.sqrt(3 / 40)]
    np.testing.assert_allclose(metric.RMSSE(trim_leading_zeros=True), scores)
    assert metric.WRMSSE(trim_leading_zeros=True, series_weight=[1, 2]) == pytest.approx(np.average(scores, weights=[1, 2]))
    assert metric.MSSE()[0] == pytest.approx(1.5)


def test_m4_ratios_of_panel_means():
    metric = ForecastingMetric([[2, 10]], [[1, 8]], y_train=[[1, 1], [2, 5]], y_benchmark=[[3, 4]])
    # sMAPE ratio uses (1/3 + 2/18)/(1/5 + 6/14). MASE ratio uses the two training scales.
    expected = 0.5 * ((1 / 3 + 2 / 18) / (1 / 5 + 6 / 14) + (1 + 2 / 4) / (1 + 6 / 4))
    assert metric.OWA() == pytest.approx(expected)
    assert metric.OWA(y_pred=metric.y_benchmark) == 1
    assert metric.MSESS(y_pred=[[0, -2]], multi_output="uniform_average") == -3


def test_direction_uses_previous_actual_including_ties():
    metric = ForecastingMetric([10, 10, 9], [11, 10, 11], horizon_weight=[1, 2, 3])
    assert metric.MDA() == pytest.approx(2 / 5)
    assert metric.MDA(y_train=[9]) == 0.5
    assert metric.MDA(horizon_weight=[0, 0, 1]) == 0
    with pytest.raises(ValueError, match="two forecast steps"):
        ForecastingMetric([1], [2]).MDA()
    with pytest.raises(ValueError, match="horizon_weight"):
        metric.MDA(horizon_weight=[1, 0, 0])


def test_zero_demand_and_weighted_intervals():
    metric = ForecastingMetric([0, 3, 100], [0, 0, 5], lower=[0, 1, 90], upper=[2, 3, 95], horizon_weight=[1, 3, 0])
    assert metric.SMAPE() == 150
    assert metric.WAPE() == 1
    assert metric.PICP() == 1
    assert metric.PINAW() == pytest.approx(2 / 3)
    assert metric.IS() == 2
    assert metric.IS(y_true=[-2, 5, 0], alpha=0.1) == 42


@pytest.mark.parametrize("name", ["MASE", "MSSE", "RMSSE", "WRMSSE", "RMAE", "RRMSE", "MSESS", "OWA",
                                  "WAPE", "MWQL", "PINAW", "MSIS", "CRPSS"])
def test_undefined_ratios(name):
    metric = ForecastingMetric([0], [1], y_train=[5, 5], y_benchmark=[0], lower=[0], upper=[1])
    kwargs = {}
    if name == "MWQL":
        kwargs = {"quantiles": [0.5], "y_pred": [[1]]}
    if name == "CRPSS":
        kwargs = {"y_pred": [[1]], "y_benchmark": [[0]]}
    method = getattr(metric, name)
    assert not np.isfinite(method(force_finite=False, **kwargs))
    assert method(finite_value=7, **kwargs) == 7
    assert method(**kwargs) == (-1e10 if name in ("MSESS", "CRPSS") else 1e10)


def test_zero_weight_drops_undefined_series():
    metric = ForecastingMetric([[0, 1]], [[0, 2]], y_train=[[0, 1], [0, 3]])
    assert np.isnan(metric.MASE(force_finite=False)[0])
    assert metric.MASE(multi_output=[0, 3], force_finite=False) == 0.5
    assert metric.WRMSSE(series_weight=[0, 3], force_finite=False) == 0.5


def test_quantile_coverage_includes_equal_observations():
    metric = ForecastingMetric([0, 1], [[0], [0]], quantiles=[0.5], horizon_weight=[1, 3])
    assert metric.QCE() == 0.25
    assert metric.MWQL() == metric.WAPE(y_pred=[0, 0]) == 1
    assert metric.MQL() == metric.MPL(y_pred=[0, 0]) == 0.375


def test_wis_matches_median_and_two_central_intervals():
    # The median is negative and all three possible interval outcomes occur.
    y = np.array([-6, -2, 5])
    grid = np.tile([-5, -4, -3, -1, 2], (3, 1))
    metric = ForecastingMetric(y, grid, quantiles=[0.05, 0.2, 0.5, 0.8, 0.95], horizon_weight=[1, 2, 1])
    median_error = np.average(abs(y - grid[:, 2]), weights=[1, 2, 1])
    wide = metric.IS(lower=grid[:, 0], upper=grid[:, 4], alpha=0.1)
    narrow = metric.IS(lower=grid[:, 1], upper=grid[:, 3], alpha=0.4)
    assert metric.WIS() == pytest.approx((0.5 * median_error + 0.05 * wide + 0.2 * narrow) / 2.5)
    assert metric.WIS() == metric.WIS(y_true=y + 100, y_pred=grid + 100)
    assert metric.WIS(quantiles=np.float32(metric.quantiles)) == pytest.approx(metric.WIS())


def test_fair_crps_keeps_small_nonzero_contributions():
    for far in (1e3, 1e18):
        draws = np.array([[0, 1, far], [-far, -1, 0]])
        # The isolated extreme member cancels out of the three-member fair score.
        metric = ForecastingMetric([0, 0], draws)
        assert metric.CRPS(fair=True) == pytest.approx(1 / 3)
        assert metric.CRPSS(y_benchmark=2 * draws, fair=True) == pytest.approx(0.5)


@pytest.mark.parametrize("fair", [False, True])
def test_crps_against_pairwise_definition(fair):
    rng = np.random.default_rng(42)
    target = rng.normal(size=(4, 3))
    draws = rng.normal(size=(4, 3, 11))
    weight = [3, 0, 2, 1]
    absolute = np.abs(draws - target[..., None]).mean(axis=-1)
    spread = np.abs(draws[..., :, None] - draws[..., None, :]).sum(axis=(-2, -1)) / (2 * 11 * (11 - fair))
    metric = ForecastingMetric(target, draws, horizon_weight=weight)
    np.testing.assert_allclose(metric.CRPS(fair=fair), np.average(absolute - spread, axis=0, weights=weight))
    np.testing.assert_allclose(metric.CRPSS(y_benchmark=draws[..., ::-1], fair=fair), 0, atol=1e-14)


def test_joint_scores_and_member_dependence():
    metric = ForecastingMetric([[0, 0]], [[[0, 2], [0, 2]]])
    assert metric.ES() == pytest.approx(np.sqrt(8) / 4)
    assert metric.VS() == 0
    # Permuting just one series preserves the marginals, but changes the dependence.
    permuted = [[[0, 2], [2, 0]]]
    np.testing.assert_allclose(metric.CRPS(), metric.CRPS(y_pred=permuted))
    assert metric.ES(y_pred=permuted) == pytest.approx(2 - np.sqrt(8) / 4)
    assert metric.VS(y_pred=permuted) == pytest.approx(4)


def test_point_mass_and_univariate_score_identities():
    metric = ForecastingMetric([0, 1], [[3], [1]])
    assert metric.ES() == metric.CRPS() == metric.MAE(y_pred=[3, 1])
    assert metric.GCRPS(y_pred=[3, 1], sigma=[0, 0]) == metric.CRPS()
    assert metric.CRPS(y_pred=[[0, 0], [1, 1]], fair=True) == 0


def test_normal_scores_against_scipy():
    target = np.array([[1, 3], [4, 7]])
    mean = np.array([[2, 3], [6, 8]])
    sigma = np.array([[0.5, 2], [1, 3]])
    metric = ForecastingMetric(target, mean, sigma=sigma, horizon_weight=[1, 2])
    expected = -norm.logpdf(target, loc=mean, scale=sigma)
    np.testing.assert_allclose(metric.NLL(), np.average(expected, axis=0, weights=[1, 2]))
    # Gaussian CRPS is E|X-y| - sigma/sqrt(pi), from the folded normal mean.
    score = foldnorm.mean(np.abs(target - mean) / sigma, scale=sigma) - sigma / np.sqrt(np.pi)
    np.testing.assert_allclose(metric.GCRPS(), np.average(score, axis=0, weights=[1, 2]))


@pytest.mark.parametrize("name, kwargs", [
    ("MAE", {"y_true": []}), ("MAE", {"y_pred": [1]}), ("MAE", {"y_pred": [1, np.inf]}),
    ("MAE", {"y_true": [np.nan, 2]}), ("MAE", {"y_true": 2}), ("MAE", {"y_true": [1j, 2]}),
    ("MAE", {"multi_output": [1, 2]}), ("MAE", {"multi_output": "raw"}), ("MAE", {"multi_output": None}),
    ("MAE", {"finite_value": [1]}), ("MAE", {"horizon_weight": [0, 0]}),
    ("MAE", {"horizon_weight": [1, -1]}), ("MAE", {"horizon_weight": [1]}),
    ("MASE", {"y_train": [[1, 2], [3, 4]]}), ("MASE", {"m": 0}), ("MASE", {"m": True}),
    ("RMSSE", {"m": 1.5}), ("RMSSE", {"m": 3}), ("MSSE", {"trim_leading_zeros": 1}),
    ("WRMSSE", {"trim_leading_zeros": True, "y_train": [0, 0, 3]}), ("WRMSSE", {"series_weight": [-1]}),
    ("RMAE", {"y_benchmark": [1]}), ("MPL", {"alpha": 2}),
    ("MQL", {**QUANTILES, "quantiles": [0.2, 0.1, 0.9]}), ("MWQL", {**QUANTILES, "quantiles": [0, 0.5, 1]}),
    ("MQL", {**QUANTILES, "quantiles": [0.5]}), ("QCE", {**QUANTILES, "quantiles": [0.2, 0.2, 0.4]}),
    ("WIS", {**QUANTILES, "quantiles": [0.1, 0.5, 0.8]}), ("WIS", {**MEMBERS, "quantiles": [0.1, 0.9]}),
    ("MQL", {**MEMBERS, "y_pred": [[2, 1], [1, 3]], "quantiles": [0.2, 0.8]}),
    ("IS", {"alpha": 0}), ("ACE", {"alpha": 1}), ("PICP", {"lower": [2, 5], "upper": [1, 6]}),
    ("MSIS", {"upper": [1]}), ("CRPS", {}), ("CRPS", {"fair": True, "y_pred": [[1], [2]]}),
    ("CRPS", {"y_pred": [[1, 2]]}), ("CRPSS", MEMBERS), ("VS", MEMBERS),
    ("VS", {"y_true": [[1, 2]], "y_pred": [[[1], [2]]], "p": 2}),
    ("NLL", {"sigma": 0}), ("GCRPS", {"sigma": -1}), ("NLL", {"sigma": [0.5]}),
])
def test_invalid_input(name, kwargs):
    metric = ForecastingMetric([2, 6], [3, 4], y_train=[1, 2, 3], lower=[1, 2], upper=[5, 5])
    with pytest.raises(ValueError):
        getattr(metric, name)(**kwargs)


@pytest.mark.parametrize("name, missing", [
    ("MASE", "y_train"), ("MSSE", "y_train"), ("OWA", "y_benchmark"),
    ("MSESS", "y_benchmark"), ("IS", "lower"), ("GCRPS", "sigma"),
])
def test_missing_forecast_inputs(name, missing):
    with pytest.raises(ValueError, match=missing):
        getattr(ForecastingMetric([2, 6], [3, 4]), name)()
