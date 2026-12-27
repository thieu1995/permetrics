#!/usr/bin/env python
# Created by "Thieu" at 09:58, 27/07/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
import pytest

from permetrics import RegressionMetric

STANDARD_METRICS = [
    "RMSLE", "WAPE", "MPL", "D2PS", "CCC",
    "EVS", "ME", "MBE", "MAE", "MSE", "RMSE", "MSLE", "MedAE", "MRE", "MPE", "MAPE", "SMAPE",
    "SMAPE_NP", "SMAPE_S", "SMAPE_S_P", "MAAPE", "MASE", "NSE", "NNSE", "WI", "R", "AR",
    "RSQ", "CI", "COD", "ACOD", "DRV", "KGE", "PCD", "CE", "KLD", "JSD", "VAF", "RAE", "RRSE",
    "A10", "A20", "A30", "NRMSE", "RSE", "COV", "COR", "EC", "OI", "CRM", "NGINI", "RGINI"
]

SAMPLE_WISE_METRICS = ["RE", "AE", "SE", "SLE"]


# Structure: (y_true, y_pred, ndim, weights_multi_output)
EDGE_CASES = [
    # 1. Standard case
    (np.array([3, -0.5, 2, 7, 5]), np.array([2.5, 0.0, 2, 8, 5]), 1, None),
    # 2. The input is a regular List instead of a NumPy Array (Check for cast type compatibility).
    ([3, -0.5, 2, 7, 5], (2.5, 0.0, 2, 8, 5), 1, None),
    # 3. Scalar values
    (5, 4, 1, None),
    # 4. Perfect Match
    (np.array([1.5, 2.0, 3.5]), np.array([1.5, 2.0, 3.5]), 1, None),
    # 5. Contains the value 0 (Very important for testing Division by Zero in metrics like MAPE)
    ([0.0, 2.0, 0.0, 4.0], np.array([0.1, 2.0, -0.1, 4.0]), 1, None),
    # 6. 2D Numpy Array (Multi-output) - 2 columns
    (
        np.array([[3, 1], [-0.5, 2], [2, 3], [7, 4], [5, 5], [6, 6]]),
        np.array([[2.5, 0.5], [0.0, 1.5], [2, 2], [8, 3], [5, 4], [3, 5]]),
        2,
        (0.3, 0.7),  # The weights must match the number of columns (in this case, 2).
    ),
    # 7. 2D Numpy Array - 3 columns (Further testing the flexibility of multi_output)
    (
        np.array([[1, 2, 3], [4, 5, 6]]),
        np.array([[1.1, 1.9, 3.2], [3.8, 5.1, 5.9]]),
        2,
        (0.2, 0.5, 0.3),  # 3 columns -> 3 weights
    ),
    # 8. Contains 0, negative number, and super small number
    ([10.0, -10.0, 1e-9], [0.0, 10.0, 0.1], 1, None),
]


# Function scope also avoids comparing different-shaped arrays in pytest 8 fixture caches.
@pytest.fixture(params=EDGE_CASES)
def rm_data(request):
    """
    This fixture will automatically run through ALL the edge cases defined above.
    """
    y_true, y_pred, dims, weights = request.param
    rm = RegressionMetric(y_true=y_true, y_pred=y_pred)
    return rm, dims, weights


@pytest.mark.parametrize("metric_name", STANDARD_METRICS)
def test_regression_metrics(rm_data, metric_name):
    """
    This single test function will iterate through all metrics and all edge cases.
    """
    rm, dims, weights = rm_data
    # Get the `rm` object verb method based on its name (e.g., `rm.EVS`).
    metric_func = getattr(rm, metric_name)

    # Initialize dynamic keyword arguments
    kwargs = {}

    # Check if the current metric requires X_shape
    metrics_requiring_xshape = ["AR2", "ACOD", "RSE"]
    if metric_name in metrics_requiring_xshape:
        # Mocking a dataset with 3 features: (n_samples, n_features)
        kwargs["X_shape"] = (100, 7)

    if dims == 1:
        res = metric_func(**kwargs)
        assert isinstance(
            res, float
        ), f"{metric_name} failed on 1D data. Expected float, got {type(res)}"

    elif dims == 2:  # Multi-output
        # 1. Test multi_output=None (Default)
        res_none = metric_func(multi_output=None, **kwargs)
        assert isinstance(
            res_none, float
        ), f"{metric_name} with multi_output=None failed."

        # 2. Test multi_output="raw_values"
        res_raw = metric_func(multi_output="raw_values", **kwargs)
        assert isinstance(
            res_raw, (list, tuple, np.ndarray)
        ), f"{metric_name} with multi_output='raw_values' failed."

        # 3. Test multi_output với weights custom
        res_weighted = metric_func(multi_output=weights, **kwargs)
        assert isinstance(
            res_weighted, float
        ), f"{metric_name} with custom weights failed."


@pytest.mark.parametrize("metric_name", SAMPLE_WISE_METRICS)
def test_sample_wise_regression_metrics(rm_data, metric_name):
    """
    Test metrics that return element-wise or sample-wise errors.
    These metrics always return an iterable structure containing individual errors.
    """
    rm, dims, _ = rm_data
    metric_func = getattr(rm, metric_name)

    # Execute the sample-wise metric function
    res = metric_func()

    # For single scalar inputs, it might return a single numeric value depending on implementation.
    # Otherwise, it must return an array-like structure.
    if isinstance(rm.y_true, (int, float)):
        assert isinstance(
            res, (float, int, list, tuple, np.ndarray)
        ), f"{metric_name} failed on single scalar input."
    else:
        assert isinstance(
            res, (list, tuple, np.ndarray)
        ), f"{metric_name} failed. Expected an array-like container for per-sample outputs, got {type(res)}."


def test_squared_log_errors_share_log1p_domain():
    rm = RegressionMetric([0, -0.5, 3], [1, 0, 3])
    expected = np.array([np.log(2) ** 2, np.log(2) ** 2, 0])
    np.testing.assert_allclose(rm.SLE(), expected)
    assert rm.MSLE() == pytest.approx(expected.mean())
    invalid = RegressionMetric([[-1, 0], [-2, 1]], [[0, 0], [-3, 1]])
    assert np.isnan(invalid.SLE()[:, 0]).all()
    np.testing.assert_array_equal(invalid.MSLE(finite_value=7), [7, 0])


def test_information_metrics_zero_probability_in_bits():
    rm = RegressionMetric([0, 1, 0], [0, 0.5, 0.5])
    assert rm.CE() == pytest.approx(1.0)
    assert rm.KLD() == pytest.approx(1.0)
    assert rm.JSD() == pytest.approx(0.31127812445913283)
    disjoint = RegressionMetric([1, 0], [0, 1])
    assert disjoint.JSD(force_finite=False) == pytest.approx(1.0)
    for metric in (disjoint.CE, disjoint.KLD):
        assert np.isposinf(metric(force_finite=False))
        assert metric(finite_value=42) == 42.0


@pytest.mark.parametrize("name", ["CE", "KLD", "JSD"])
def test_negative_probability_fallback_per_output(name):
    rm = RegressionMetric([[-1, 0], [2, 1]], [[0, 0], [1, 1]])
    metric = getattr(rm, name)
    np.testing.assert_array_equal(metric(finite_value=7), [7, 0])
    assert np.isnan(metric(force_finite=False)[0])


@pytest.mark.parametrize("name, expected", [("A10", 0.2), ("A20", 0.4), ("A30", 0.6)])
def test_accuracy_indices_ignore_undefined_ratios(name, expected):
    rm = RegressionMetric([0, 1, 9, 12, 13], [0, 0, 10, 10, 10])
    assert getattr(rm, name)() == pytest.approx(expected)


def test_relative_errors_with_zero_targets():
    rm = RegressionMetric([0, 0], [1, -1])
    np.testing.assert_array_equal(rm.RE(), [np.inf, -np.inf])
    assert np.isnan(rm.MPE(force_finite=False))
    assert np.isposinf(rm.MAPE(force_finite=False))
    assert rm.MAAPE() == pytest.approx(np.pi / 2)
    for metric in (rm.MRE, rm.MPE, rm.MAPE):
        assert metric(finite_value=7) == 7.0


@pytest.mark.parametrize("name", [
    "EVS", "NSE", "NNSE", "WI", "COD", "ACOD", "R", "AR", "RSQ", "CI", "KGE", "VAF", "COR", "EC", "OI"
])
def test_constant_column_preserves_fallback_and_valid_output(name):
    data = [[2, 1], [2, 2], [2, 3], [2, 4]]
    method = getattr(RegressionMetric(data, data), name)
    kwargs = {"X_shape": (4, 1)} if name == "ACOD" else {}
    expected = 100.0 if name == "VAF" else 1.0
    np.testing.assert_allclose(method(finite_value=-7, **kwargs), [-7, expected])
    raw = method(force_finite=False, **kwargs)
    assert np.isnan(raw[0])
    assert raw[1] == pytest.approx(expected)


def test_constant_target_and_zero_sum_raw_ratios():
    rm = RegressionMetric([1], [2])
    assert np.isneginf(rm.NSE(force_finite=False))
    assert rm.COV(sample=True, finite_value=42) == 42
    zero_sum = RegressionMetric([-1, 1], [1, 2])
    for method in (zero_sum.DRV, zero_sum.CRM):
        assert np.isposinf(method(force_finite=False))
        assert method(finite_value=-7) == -7


def test_wape_uses_total_absolute_magnitude():
    rm = RegressionMetric([[0, 0], [-4, 0], [6, 0]], [[2, 0], [-4, 1], [5, 0]])
    np.testing.assert_allclose(rm.WAPE(finite_value=7), [0.3, 7])
    assert np.isposinf(rm.WAPE(force_finite=False)[1])
    assert rm.WAPE([0], [0], finite_value=-7) == -7


def test_rmsle_invalid_column_and_scalar():
    rm = RegressionMetric([[0, -1], [3, 0]], [[1, 2], [3, 0]])
    np.testing.assert_allclose(rm.RMSLE(finite_value=9), [np.log(2) / np.sqrt(2), 9])
    assert np.isnan(rm.RMSLE(force_finite=False)[1])
    assert rm.RMSLE(0, 1) == pytest.approx(np.log(2))


def test_pinball_baseline_and_constant_targets():
    rm = RegressionMetric([0, 1, 3], [1, 1, 1])
    assert rm.MPL() == pytest.approx(0.5 * rm.MAE())
    assert rm.D2PS() == pytest.approx(0.0)
    assert rm.D2PS([1, 1], [1, 1]) == 1.0
    assert rm.D2PS([1, 1], [2, 1], finite_value=-7) == -7
    assert np.isneginf(rm.D2PS([1, 1], [2, 1], force_finite=False))
    assert np.isnan(rm.D2PS(1, 1, force_finite=False))
    assert rm.D2PS([0, 1, 3], [0, 0, 0], alpha=0.1) == pytest.approx(0.0)


@pytest.mark.parametrize("alpha", [np.uint8(0), np.uint64(1)])
def test_pinball_unsigned_quantile_endpoints(alpha):
    rm = RegressionMetric([0, 2], [1, 1])
    assert rm.MPL(alpha=alpha) == 0.5
    assert rm.D2PS(alpha=alpha, finite_value=-7) == -7


def test_empty_regression_data_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        RegressionMetric([], []).MPL()


@pytest.mark.parametrize("alpha", [-0.1, 1.1, np.nan, True, "0.5", [0.5]])
def test_quantile_validation(alpha):
    rm = RegressionMetric([1, 2], [2, 3])
    for method in (rm.MPL, rm.D2PS):
        with pytest.raises(ValueError, match="alpha"):
            method(alpha=alpha)


@pytest.mark.parametrize("name, expected", [("PCC", -1), ("APCC", 1)])
def test_pearson_decimal_constants_in_either_input(name, expected):
    truth = [[0.1, 1, 1], [0.1, 2, 2], [0.1, 3, 3]]
    pred = [[1, 0.2, 3], [2, 0.2, 2], [3, 0.2, 1]]
    metric = getattr(RegressionMetric(truth, pred), name)
    np.testing.assert_allclose(metric(force_finite=False), [np.nan, np.nan, expected])
    np.testing.assert_allclose(metric(finite_value=-7), [-7, -7, expected])
    assert np.isnan(metric([0.1] * 3, [0.2] * 3, force_finite=False))


def test_ccc_penalizes_a_constant_shift():
    rm = RegressionMetric([1, 2, 3], [2, 3, 4])
    assert rm.PCC() == pytest.approx(1.0)
    assert rm.CCC() == pytest.approx(4 / 7)
    assert rm.CCC([1, 2], [2, 1]) == pytest.approx(-1)
    assert rm.CCC([1, 1], [1, 1], finite_value=-7) == -7
    assert np.isnan(rm.CCC(1, 1, force_finite=False))


def test_ccc_handles_decimal_constants_per_output():
    values = [[0.1, 1], [0.1, 2], [0.1, 3]]
    rm = RegressionMetric(values, values)
    np.testing.assert_allclose(rm.CCC(finite_value=7), [7, 1])
    assert np.isnan(rm.CCC(force_finite=False)[0])
    assert rm.CCC([0.1] * 3, [0.2] * 3) == 0
