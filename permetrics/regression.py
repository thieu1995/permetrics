#!/usr/bin/env python
# Created by "Thieu" at 18:07, 18/07/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from permetrics.evaluator import Evaluator
from permetrics.utils import regressor_util as ru
from permetrics.utils import data_util as du
import numpy as np


class RegressionMetric(Evaluator):
    """
    Defines a RegressionMetric class that hold all regression metrics (for both regression and time-series problems)

        + An extension of scikit-learn metrics section, with the addition of many more regression metrics.
        + https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics
        + Some methods in scikit-learn can't generate the multi-output metrics, we re-implement all of them and allow multi-output metrics
        + Therefore, we support calculate the multi-output metrics for all methods

    Parameters
    ----------
    y_true: tuple, list, np.ndarray, default = None
        The ground truth values.

    y_pred: tuple, list, np.ndarray, default = None
        The prediction values.
    """

    SUPPORT = {
        "EVS": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "ME": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MBE": {"type": "unknown", "range": "(-inf, +inf)", "best": "0"},
        "MSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MSLE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RMSLE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MPL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "D2PS": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "MedAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MRE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MRB": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MPE": {"type": "unknown", "range": "(-inf, +inf)", "best": "0"},
        "MAPE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "WAPE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "SMAPE": {"type": "min", "range": "[0, 200]", "best": "0"},
        "SMAPE_NP": {"type": "min", "range": "[0, 2]", "best": "0"},
        "SMAPE_S": {"type": "min", "range": "[0, 1]", "best": "0"},
        "SMAPE_S_P": {"type": "min", "range": "[0, 100]", "best": "0"},
        "MAAPE": {"type": "min", "range": "[0, +1.5708)", "best": "0"},
        "MASE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "NSE": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "NNSE": {"type": "max", "range": "(0, 1]", "best": "1"},
        "WI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "R": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "PCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "CCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "AR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "APCC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "R2S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RSQ": {"type": "max", "range": "[0, 1]", "best": "1"},
        "R2": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "COD": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "AR2": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "ACOD": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "CI": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "DRV": {"type": "unknown", "range": "(-inf, +inf)", "best": "1"},
        "KGE": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "NGINI": {"type": "max", "range": "[-1, +1]", "best": "1"},
        "RGINI": {"type": "min", "range": "[0, +1]", "best": "0"},
        "PCD": {"type": "max", "range": "[0, 1]", "best": "1"},
        "CE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "KLD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "JSD": {"type": "min", "range": "[0, 1]", "best": "0"},
        "VAF": {"type": "max", "range": "(-inf, 100)", "best": "100"},
        "RAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RRSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "A10": {"type": "max", "range": "[0, 1]", "best": "1"},
        "A20": {"type": "max", "range": "[0, 1]", "best": "1"},
        "A30": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NRMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "COV": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "COR": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "EC": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "OI": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "CRM": {"type": "min", "range": "(-inf, +inf)", "best": "0"},
        "RE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RB": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "AE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "SE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "SLE": {"type": "min", "range": "[0, +inf)", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, **kwargs):
        super().__init__(y_true, y_pred, **kwargs)

    @staticmethod
    def get_support(name=None, verbose=True):
        if name == "all":
            if verbose:
                for key, value in RegressionMetric.SUPPORT.items():
                    print(f"Metric {key} : {value}")
            return RegressionMetric.SUPPORT
        if name not in list(RegressionMetric.SUPPORT.keys()):
            raise ValueError(f"RegressionMetric doesn't support metric named: {name}")
        else:
            if verbose:
                print(f"Metric {name}: {RegressionMetric.SUPPORT[name]}")
            return RegressionMetric.SUPPORT[name]

    def get_processed_data(self, y_true=None, y_pred=None, **kwargs):
        """
        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values

        Returns:
            y_true_final: y_true used in evaluation process.
            y_pred_final: y_pred used in evaluation process
            n_out: Number of outputs
        """
        if (y_true is not None) and (y_pred is not None):
            y_true, y_pred, n_out = du.format_regression_data_type(y_true, y_pred)
        else:
            if (self.y_true is not None) and (self.y_pred is not None):
                y_true, y_pred, n_out = du.format_regression_data_type(self.y_true, self.y_pred)
            else:
                raise ValueError("y_true or y_pred is None. You need to pass y_true and y_pred to object creation or function called.")
        return y_true, y_pred, n_out

    def explained_variance_score(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Explained Variance Score (EVS)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): EVS metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_explained_variance(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def max_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Max Error (ME)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): ME metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.max(np.abs(y_true - y_pred), axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_bias_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Bias Error (MBE)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MBE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.mean(y_pred - y_true, axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_absolute_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Absolute Error (MAE)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MAE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.sum(np.abs(y_pred - y_true), axis=0) / len(y_true)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_squared_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Squared Error (MSE)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MSE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.mean((y_true - y_pred) ** 2, axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def root_mean_squared_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Root Mean Squared Error (RMSE)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): RMSE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_squared_log_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Squared Log Error (MSLE)
        Link: https://peltarion.com/knowledge-center/documentation/modeling-view/build-an-ai-model/loss-functions/mean-squared-logarithmic-error-(msle)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 1.0)

        Returns:
            result (float, int, np.ndarray): MSLE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.mean(ru.calculate_squared_log_error(y_true, y_pred), axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def root_mean_squared_log_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """Return the square root of the mean squared log1p error per output.

        Both inputs must exceed -1. Invalid columns use finite_value when
        force_finite is True. Aggregation takes place after the square root.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.sqrt(np.mean(ru.calculate_squared_log_error(y_true, y_pred), axis=0))
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value)

    def mean_pinball_loss(self, y_true=None, y_pred=None, alpha=0.5, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """Evaluate predicted quantiles at level alpha in [0, 1].

        Underestimates receive weight alpha and overestimates receive weight
        1 - alpha. The median loss at alpha=0.5 is half the mean absolute error.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        alpha = ru.validate_quantile_level(alpha)
        result = ru.calculate_mean_pinball_loss(y_true, y_pred, alpha)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value)

    def d2_pinball_score(self, y_true=None, y_pred=None, alpha=0.5, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """Return the fraction of pinball loss explained relative to a constant quantile.

        Each output uses its own empirical alpha quantile. With force_finite=True,
        a zero baseline loss gives 1 for zero model loss and finite_value otherwise.
        A single observation always gives finite_value or NaN.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        alpha = ru.validate_quantile_level(alpha)
        loss = ru.calculate_mean_pinball_loss(y_true, y_pred, alpha)
        if len(y_true) < 2:
            result = np.full(n_out, np.nan)
        else:
            # A sample quantile minimizes pinball loss. Linear interpolation
            # between adjacent observations need not be a minimizer.
            baseline = np.quantile(y_true, alpha, axis=0, method="averaged_inverted_cdf")
            reference = ru.calculate_mean_pinball_loss(y_true, baseline, alpha)
            result = 1 - ru.divide(loss, reference)
            if force_finite:
                result = np.where((reference == 0) & (loss == 0), 1.0, result)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value)

    def median_absolute_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Median Absolute Error (MedAE)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MedAE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.median(np.abs(y_true - y_pred), axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_relative_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Relative Error (MRE) - Mean Relative Bias (MRB)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MRE (MRB) metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.mean(np.abs(ru.divide(y_pred - y_true, y_true)), axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_percentage_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Percentage Error (MPE)
        Link: https://www.dataquest.io/blog/understanding-regression-error-metrics/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MPE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        errors = ru.divide(y_true - y_pred, y_true)
        # Opposite infinities from zero targets give an undefined signed mean.
        with np.errstate(invalid="ignore"):
            result = np.mean(errors, axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_absolute_percentage_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Absolute Percentage Error (MAPE)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MAPE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.mean(np.abs(ru.divide(y_true - y_pred, y_true)), axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def weighted_absolute_percentage_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """Return total absolute error divided by total absolute target magnitude.

        The result is a ratio. Individual targets may be zero. All-zero target
        columns use finite_value when force_finite is True.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.divide(np.sum(np.abs(y_true - y_pred), axis=0), np.sum(np.abs(y_true), axis=0))
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value)

    def _symmetric_mean_absolute_percentage_error(self, y_true=None, y_pred=None, version="simplified", percentage=False,
                                                  multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Symmetric Mean Absolute Percentage Error (SMAPE).

        Args:
            y_true (tuple, list, np.ndarray): Ground truth values.
            y_pred (tuple, list, np.ndarray): Prediction values.
            version (str): SMAPE version variant:
                - "simplified": Range [0, 1] (or [0, 100%]). Makridakis (1993).
                - "original": Range [0, 2] (or [0, 200%]). Armstrong (1985).
            percentage (bool): If True, multiplies the final result by 100.
            multi_output (str/list): Evaluation weight or raw array configuration.
            force_finite (bool): Replaces non-finite values with finite_value.
            finite_value (float): Replacement value for NaNs/Infs (Default = 0.0).

        Returns:
            result (float, int, np.ndarray): SMAPE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        denominator = np.abs(y_true) + np.abs(y_pred)
        numerator = np.abs(y_pred - y_true)

        with np.errstate(divide="ignore", invalid="ignore"):
            if version == "simplified":
                res_elements = numerator / denominator
            elif version == "original":
                res_elements = 2.0 * numerator / denominator
            else:
                raise ValueError("Invalid version. Choose either 'simplified' or 'original'.")
            res_elements = np.where((y_true == 0) & (y_pred == 0), 0.0, res_elements)

        result = np.mean(res_elements, axis=0)
        if percentage:
            result = result * 100.0

        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def symmetric_mean_absolute_percentage_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=200., **kwargs):
        """
        Symmetric Mean Absolute Percentage Error (SMAPE).
        Original version. Range [0, 200%].
        References: Forecasting, Long-Range. "From Crystal Ball to Computer." Scott Armstrong Robert J. Genetski (1978).
        """
        return self._symmetric_mean_absolute_percentage_error(y_true, y_pred, version="original", percentage=True,
                                                              multi_output=multi_output, force_finite=force_finite, finite_value=finite_value)

    def symmetric_mean_absolute_percentage_error_np(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=2., **kwargs):
        """
        Symmetric Mean Absolute Percentage Error (SMAPE_NP)
        Original version. Range [0, 2].
        References: Forecasting, Long-Range. "From Crystal Ball to Computer." Scott Armstrong Robert J. Genetski (1978).
        """
        return self._symmetric_mean_absolute_percentage_error(y_true, y_pred, version="original", percentage=False,
                                                              multi_output=multi_output, force_finite=force_finite, finite_value=finite_value)

    def symmetric_mean_absolute_percentage_error_simplified(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Symmetric Mean Absolute Percentage Error Simplified (SMAPE_S).
        Simplified version of SMAPE with Range [0, 1] (or [0, 100%]), smaller is better.
        References: Makridakis, Spyros. "Accuracy measures: theoretical and practical concerns." International journal of forecasting 9.4 (1993): 527-529.
        """
        return self._symmetric_mean_absolute_percentage_error(y_true, y_pred, version="simplified", percentage=False,
                                                              multi_output=multi_output, force_finite=force_finite, finite_value=finite_value)

    def symmetric_mean_absolute_percentage_error_simplified_p(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=100., **kwargs):
        """
        Symmetric Mean Absolute Percentage Error Simplified (SMAPE_S_P).
        Simplified version of SMAPE with Range [0, 1] (or [0, 100%]), smaller is better.
        References: Makridakis, Spyros. "Accuracy measures: theoretical and practical concerns." International journal of forecasting 9.4 (1993): 527-529.
        """
        return self._symmetric_mean_absolute_percentage_error(y_true, y_pred, version="simplified", percentage=True,
                                                              multi_output=multi_output, force_finite=force_finite, finite_value=finite_value)

    def mean_arctangent_absolute_percentage_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1.0, **kwargs):
        """
        Mean Arctangent Absolute Percentage Error (MAAPE)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): MAAPE metric for single column or multiple columns (radian values)
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = np.mean(np.arctan(np.abs(ru.divide(y_true - y_pred, y_true))), axis=0)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def mean_absolute_scaled_error(self, y_true=None, y_pred=None, m=1, multi_output="raw_values", force_finite=True, finite_value=1e10, **kwargs):
        """
        Mean Absolute Scaled Error (MASE)
        Link: https://en.wikipedia.org/wiki/Mean_absolute_scaled_error

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            m (int): m = 1 for non-seasonal data, m > 1 for seasonal data. (Optional, default = 1)
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 1e10)

        Returns:
            result (float, int, np.ndarray): MASE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)

        if y_true.shape[0] <= m:
            result = np.full(n_out, np.nan) if n_out > 1 else np.nan
            return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)
        numerator = np.mean(np.abs(y_true - y_pred), axis=0)
        denominator = np.mean(np.abs(y_true[m:] - y_true[:-m]), axis=0)
        result = ru.divide(numerator, denominator)

        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def nash_sutcliffe_efficiency(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Nash-Sutcliffe Efficiency (NSE)
        Link: https://agrimetsoft.com/calculators/Nash%20Sutcliffe%20model%20Efficiency%20coefficient

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): NSE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_nse(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def normalized_nash_sutcliffe_efficiency(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Normalize Nash-Sutcliffe Efficiency (NNSE)
        Link: https://agrimetsoft.com/calculators/Nash%20Sutcliffe%20model%20Efficiency%20coefficient

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): NSE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        nse = ru.calculate_nse(y_true, y_pred)
        result = 1. / (2. - nse)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def willmott_index(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Willmott Index (WI)

        Notes
        ~~~~~
            + Reference evapotranspiration for Londrina, Paraná, Brazil: performance of different estimation methods
            + https://www.researchgate.net/publication/319699360_Reference_evapotranspiration_for_Londrina_Parana_Brazil_performance_of_different_estimation_methods

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): WI metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_wi(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def coefficient_of_determination(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Coefficient of Determination (COD/R2)

        Notes
        ~~~~~
            + https://scikit-learn.org/stable/modules/model_evaluation.html#r2-score
            + Scikit-learn and other websites denoted COD as R^2 (or R squared), it leads to the misunderstanding of R^2 in which R is PCC.
            + We should denote it as COD or R2 only.

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): R2 metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_nse(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def adjusted_coefficient_of_determination(self, y_true=None, y_pred=None, X_shape=None,
                                              multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Adjusted Coefficient of Determination (ACOD/AR2)

        Notes
        ~~~~~
            + https://dziganto.github.io/data%20science/linear%20regression/machine%20learning/python/Linear-Regression-101-Metrics/
            + Scikit-learn and other websites denoted COD as R^2 (or R squared), it leads to the misunderstanding of R^2 in which R is PCC.
            + We should denote it as COD or R2 only.

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            X_shape (tuple, list, np.ndarray): The shape of X_train dataset
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): AR2 metric for single column or multiple columns
        """
        if X_shape is None:
            raise ValueError("You need to pass the shape of X_train dataset to calculate Adjusted R2.")
        if len(X_shape) != 2 or X_shape[0] < 4 or X_shape[1] < 1:
            raise ValueError("You need to pass the real shape of X_train dataset to calculate Adjusted R2.")
        dft = X_shape[0] - 1.0
        dfe = X_shape[0] - X_shape[1] - 1.0
        df_final = dft / dfe
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_nse(y_true, y_pred, adjustment=df_final)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def pearson_correlation_coefficient(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=-1.0, **kwargs):
        """
        Pearson’s Correlation Coefficient (PCC or R)
        Notes
        ~~~~~
            + Reference evapotranspiration for Londrina, Paraná, Brazil: performance of different estimation methods
            + Remember no absolute in the equations
            + https://en.wikipedia.org/wiki/Pearson_correlation_coefficient

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): R metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_pcc(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def concordance_correlation_coefficient(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """Measure agreement with the identity line using Lin's coefficient.

        Differences in means or scales reduce agreement even for perfectly
        correlated predictions. Equal constant columns have zero denominator.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_concordance_correlation_coefficient(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value)

    def absolute_pearson_correlation_coefficient(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Absolute Pearson’s Correlation Coefficient (APCC or AR)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): AR metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_absolute_pcc(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def pearson_correlation_coefficient_square(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        (Pearson’s Correlation Index)^2 = R^2 = R2S = RSQ (R square)

        Notes
        ~~~~~
            + Do not misunderstand between R2s and R2 (Coefficient of Determination), they are different
            + Most of online tutorials (article, wikipedia,...) or even scikit-learn library are denoted the wrong R2s and R2.
            + R^2 = R2s = R squared should be (Pearson’s Correlation Index)^2
            + Meanwhile, R2 = Coefficient of Determination
            + https://en.wikipedia.org/wiki/Pearson_correlation_coefficient

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): R2s metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_pcc(y_true, y_pred)**2
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def confidence_index(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Confidence Index (or Performance Index): CI (PI)

        Notes
        ~~~~~
            - Reference evapotranspiration for Londrina, Paraná, Brazil: performance of different estimation methods
            - > 0.85,          Excellent
            - 0.76-0.85,       Very good
            - 0.66-0.75,       Good
            - 0.61-0.65,       Satisfactory
            - 0.51-0.60,       Poor
            - 0.41-0.50,       Bad
            - < 0.40,          Very bad

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): CI (PI) metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        r = ru.calculate_pcc(y_true, y_pred)
        d = ru.calculate_wi(y_true, y_pred)
        result = r * d
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def deviation_of_runoff_volume(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=10., **kwargs):
        """
        Deviation of Runoff Volume (DRV)
        Link: https://rstudio-pubs-static.s3.amazonaws.com/433152_56d00c1e29724829bad5fc4fd8c8ebff.html

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): DRV metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.divide(np.sum(y_pred, axis=0), np.sum(y_true, axis=0))
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def kling_gupta_efficiency(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Kling-Gupta Efficiency (KGE)
        Link: https://rstudio-pubs-static.s3.amazonaws.com/433152_56d00c1e29724829bad5fc4fd8c8ebff.html

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): KGE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        m1, m2 = np.mean(y_true, axis=0), np.mean(y_pred, axis=0)
        r = ru.calculate_pcc(y_true, y_pred)
        beta = ru.divide(m2, m1)
        cv_pred = ru.divide(np.std(y_pred, axis=0), m2)
        cv_true = ru.divide(np.std(y_true, axis=0), m1)
        gamma = ru.divide(cv_pred, cv_true)
        result = 1. - np.sqrt((r - 1.) ** 2 + (beta - 1.) ** 2 + (gamma - 1.) ** 2)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def prediction_of_change_in_direction(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Prediction of Change in Direction (PCD)

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): PCD metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)

        if y_true.shape[0] < 2:
            result = np.full(n_out, np.nan) if n_out > 1 else np.nan
            return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)
        d = np.diff(y_true, axis=0)
        dp = np.diff(y_pred, axis=0)
        result = np.mean((d * dp) > 0, axis=0)

        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def cross_entropy(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=-1., **kwargs):
        """
        Cross Entropy (CE)

        Notes
        ~~~~~
            + Greater value of Entropy, the greater the uncertainty for probability distribution and smaller the value the less the uncertainty
            + https://datascience.stackexchange.com/questions/20296/cross-entropy-loss-explanation

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = -1.0)

        Returns:
            result (float, int, np.ndarray): CE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_entropy(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def kullback_leibler_divergence(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=-1., **kwargs):
        """
        Kullback-Leibler Divergence (KLD)
        Link: https://machinelearningmastery.com/divergence-between-probability-distributions/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = -1.0)

        Returns:
            result (float, int, np.ndarray): KLD metric (bits) for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_kld(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def jensen_shannon_divergence(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1., **kwargs):
        """
        Jensen-Shannon Divergence (JSD)
        Link: https://machinelearningmastery.com/divergence-between-probability-distributions/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 1.0)

        Returns:
            result (float, int, np.ndarray): JSD metric (bits) for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        m = 0.5 * (y_true + y_pred)
        result = 0.5 * (ru.calculate_kld(y_true, m) + ru.calculate_kld(y_pred, m))
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def variance_accounted_for(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Variance Accounted For between 2 signals (VAF)
        Link: https://www.dcsc.tudelft.nl/~jwvanwingerden/lti/doc/html/vaf.html

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): VAF metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_explained_variance(y_true, y_pred) * 100
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def root_relative_squared_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Root Relative Squared Error (RRSE)

        Notes
        ~~~~~
            + WEKA Standard: https://waikato.github.io/weka-wiki/formats_and_processing/evaluating_models/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): RRSE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)

        numerator = np.sum((y_true - y_pred) ** 2, axis=0)
        y_mean = np.mean(y_true, axis=0)
        denominator = np.sum((y_true - y_mean) ** 2, axis=0)
        result = np.sqrt(ru.divide(numerator, denominator))

        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def relative_absolute_error(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=1e10, **kwargs):
        """
        Relative Absolute Error (RAE)

        Notes
        ~~~~~
            + WEKA Standard: https://waikato.github.io/weka-wiki/formats_and_processing/evaluating_models/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): RAE metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)

        numerator = np.sum(np.abs(y_true - y_pred), axis=0)
        y_mean = np.mean(y_true, axis=0)
        denominator = np.sum(np.abs(y_true - y_mean), axis=0)
        result = ru.divide(numerator, denominator)

        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def a10_index(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        A10 index (A10)

        Notes
        ~~~~~
            + a10-index is engineering index for evaluating artificial intelligence models by showing the number of samples
            + that fit the prediction values with a deviation of ±10% compared to experimental values
            + https://www.mdpi.com/2076-3417/9/18/3715/htm

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): A10 metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_accuracy_index(y_true, y_pred, 0.1)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def a20_index(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        A20 index (A20)

        Notes
        ~~~~~
            + a20-index evaluated metric by showing the number of samples that fit the prediction values with a deviation of ±20% compared to experimental values
            + https://www.mdpi.com/2076-3417/9/18/3715/htm

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): A20 metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_accuracy_index(y_true, y_pred, 0.2)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def a30_index(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        A30 index (A30)

        Note: a30-index evaluated metric by showing the number of samples that fit the prediction values with a deviation of ±30% compared to experimental values

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): A30 metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_accuracy_index(y_true, y_pred, 0.3)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def normalized_root_mean_square_error(self, y_true=None, y_pred=None, normalization="mean",
                                          multi_output="raw_values", force_finite=True, finite_value=1e10, **kwargs):
        """
        Normalized Root Mean Square Error (NRMSE).

        References:
            + https://www.marinedatascience.co/blog/2019/01/07/normalizing-the-rmse/
            + https://en.wikipedia.org/wiki/Root-mean-square_deviation#Normalized_root-mean-square_deviation
            + https://search.r-project.org/CRAN/refmans/hydroGOF/html/nrmse.html

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            normalization (str): The method to normalize RMSE. Valid values:
                - "mean": Normalizes by the mean of y_true (also known as CV(RMSE)).
                - "range": Normalizes by the difference between max and min of y_true.
                - "std": Normalizes by the standard deviation of y_true.
                - "iqr": Normalizes by the Interquartile Range (Q3 - Q1) of y_true.
            multi_output: Can be "raw_values" or list weights of variables.
            force_finite (bool): Replace NaN or Inf results with `finite_value`.
            finite_value (float): Replacement value for Non-finite errors.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        rmse = np.sqrt(np.mean((y_pred - y_true) ** 2, axis=0))

        if normalization == "mean":
            denominator = np.mean(y_true, axis=0)
        elif normalization == "range":
            denominator = np.max(y_true, axis=0) - np.min(y_true, axis=0)
        elif normalization == "std":
            denominator = np.std(y_true, axis=0)
        elif normalization == "iqr":
            q75, q25 = np.percentile(y_true, [75, 25], axis=0)
            denominator = q75 - q25
        else:
            raise ValueError("normalization must be 'mean', 'range', 'std', or 'iqr'")

        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denominator == 0, 0.0 if np.all(rmse == 0) else np.inf, rmse / denominator)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def residual_standard_error(self, y_true=None, y_pred=None, X_shape=None, multi_output="raw_values", force_finite=True, finite_value=1., **kwargs):
        """
        Residual Standard Error (RSE)

        Links:
            + https://www.statology.org/residual-standard-error-r/
            + https://machinelearningmastery.com/degrees-of-freedom-in-machine-learning/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            X_shape (tuple, list, np.ndarray): The shape of X_train dataset
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): RSE metric for single column or multiple columns
        """
        if X_shape is None:
            raise ValueError("You need to pass the shape of X_train dataset to calculate RSE.")
        if len(X_shape) != 2 or X_shape[0] < 4 or X_shape[1] < 1:
            raise ValueError("You need to pass the real shape of X_train dataset to calculate RSE.")
        df_residuals = X_shape[0] - X_shape[1] - 1.0

        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        ss_residuals = np.sum((y_true - y_pred) ** 2, axis=0)
        result = np.sqrt(ss_residuals / df_residuals)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def covariance(self, y_true=None, y_pred=None, sample=False, multi_output="raw_values", force_finite=True, finite_value=-10., **kwargs):
        """
        Covariance (COV)
            + is a measure of the relationship between two random variables
            + evaluates how much – to what extent – the variables change together
            + does not assess the dependency between variables
            + Positive covariance: Indicates that two variables tend to move in the same direction.
            + Negative covariance: Reveals that two variables tend to move in inverse directions.

        Links:
            + https://corporatefinanceinstitute.com/resources/data-science/covariance/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            sample (bool): sample covariance or population covariance. See the website above for more details
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): COV metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        denominator = len(y_true) - 1 if sample else len(y_true)
        s1 = y_true - np.mean(y_true, axis=0)
        s2 = y_pred - np.mean(y_pred, axis=0)
        result = ru.divide(np.sum(s1 * s2, axis=0), denominator)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def correlation(self, y_true=None, y_pred=None, sample=False, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Correlation (COR)
        Links: https://corporatefinanceinstitute.com/resources/data-science/covariance/

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            sample (bool): sample covariance or population covariance. See the website above for more details
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): COR metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        denominator = len(y_true) - 1 if sample else len(y_true)
        s1 = y_true - np.mean(y_true, axis=0)
        s2 = y_pred - np.mean(y_pred, axis=0)
        cov = ru.divide(np.sum(s1 * s2, axis=0), denominator)
        den = np.std(y_true, axis=0) * np.std(y_pred, axis=0)
        result = ru.divide(cov, den)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def efficiency_coefficient(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Efficiency Coefficient (EC)
        Links: https://doi.org/10.1016/j.solener.2019.01.037

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): EC metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.calculate_ec(y_true, y_pred)
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def overall_index(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0., **kwargs):
        """
        Overall Index (OI)
        Links: https://doi.org/10.1016/j.solener.2019.01.037

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): OI metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        ec = ru.calculate_ec(y_true, y_pred)
        rmse = np.sqrt(ru.calculate_mse(y_true, y_pred))
        result = (1 - ru.divide(rmse, np.ptp(y_true, axis=0)) + ec) / 2.0
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def coefficient_of_residual_mass(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=-1.0, **kwargs):
        """
        Coefficient of Residual Mass (CRM)
        Links: https://doi.org/10.1016/j.csite.2022.101797

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values
            multi_output: Can be "raw_values" or list weights of variables such as [0.5, 0.2, 0.3] for 3 columns, (Optional, default = "raw_values")
            force_finite (bool): When result is not finite, it can be NaN or Inf.
                Their result will be replaced by `finite_value` (Optional, default = True)
            finite_value (float): The finite value used to replace Inf or NaN result (Optional, default = 0.0)

        Returns:
            result (float, int, np.ndarray): CRM metric for single column or multiple columns
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        result = ru.divide(np.sum(y_pred, axis=0) - np.sum(y_true, axis=0), np.sum(y_true, axis=0))
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def normalized_gini_coefficient(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Normalized Gini Coefficient for Regression (Actuarial Lorenz / Ranking Power).
        Measures how well the predictions rank the actual continuous targets.
        Best possible score is 1.0 (perfect ranking), 0.0 is random ranking. Range = [-1, 1].

        References
        ~~~~~~~~~~

        + Frees, Edward W., Glenn Meyers, and A. David Cummings. "Summarizing insurance scores using a Gini index."
          Journal of the American Statistical Association 106.495 (2011): 1085-1098.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)

        def _actuarial_gini_col(yt, yp):
            if np.all(yt == 0):
                return 0.0
            n = len(yt)

            # Sort y_true based on decrease order
            idx_pred = np.argsort(-yp)
            yt_sorted_by_pred = yt[idx_pred]

            idx_true = np.argsort(-yt)
            yt_sorted_by_true = yt[idx_true]

            weights = np.arange(n, 0, -1)
            cov_model = np.sum(weights * yt_sorted_by_pred)
            cov_optimal = np.sum(weights * yt_sorted_by_true)
            base_shift = np.sum(yt) * (n + 1) / 2.0

            denominator = cov_optimal - base_shift
            if denominator == 0:
                return 0.0
            return (cov_model - base_shift) / denominator

        if y_true.ndim == 1:
            result = _actuarial_gini_col(y_true, y_pred)
        else:
            result = np.array([_actuarial_gini_col(y_true[:, i], y_pred[:, i]) for i in range(n_out)])
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def residual_gini_index(self, y_true=None, y_pred=None, multi_output="raw_values", force_finite=True, finite_value=0.0, **kwargs):
        """
        Gini Index of Absolute Residuals (Error Dispersion).

        References
        ~~~~~~~~~~

        + Yitzhaki, Shlomo, and Edna Schechtman. The Gini methodology: a primer on a statistical methodology. Vol. 272. Springer Science & Business Media, 2012.
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        abs_residuals = np.abs(y_true - y_pred)

        def _gini_of_1d_error(arr):
            if np.sum(arr) == 0:
                return 0.0
            arr_sorted = np.sort(arr)
            n = len(arr_sorted)
            return (2.0 * np.sum(np.arange(1, n + 1) * arr_sorted) / (n * np.sum(arr_sorted))) - (n + 1) / n
        if y_true.ndim == 1:
            result = _gini_of_1d_error(abs_residuals)
        else:
            result = np.array([_gini_of_1d_error(abs_residuals[:, i]) for i in range(n_out)])
        return self.get_output_result(result, n_out, multi_output, force_finite, finite_value=finite_value)

    def single_relative_error(self, y_true=None, y_pred=None, **kwargs):
        """
        Relative Error (RE)
        Note: Computes the relative error between two numbers, or for element between a pair of list, tuple or numpy arrays.

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values

        Returns:
            result (np.ndarray): RE metric
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        return ru.divide(y_pred, y_true) - 1

    def single_absolute_error(self, y_true=None, y_pred=None, **kwargs):
        """
        Absolute Error (AE)
        Note: Computes the absolute error between two numbers, or for element between a pair of list, tuple or numpy arrays.

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values

        Returns:
            result (np.ndarray): AE metric
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        return np.abs(y_true) - np.abs(y_pred)

    def single_squared_error(self, y_true=None, y_pred=None, **kwargs):
        """
        Squared Error (SE)
        Note: Computes the squared error between two numbers, or for element between a pair of list, tuple or numpy arrays.

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values

        Returns:
            result (np.ndarray): SE metric
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        return (y_true - y_pred) ** 2

    def single_squared_log_error(self, y_true=None, y_pred=None, **kwargs):
        """
        Squared Log Error (SLE)
        Note: Computes the squared log error between two numbers, or for element between a pair of list, tuple or numpy arrays.

        Args:
            y_true (tuple, list, np.ndarray): The ground truth values
            y_pred (tuple, list, np.ndarray): The prediction values

        Returns:
            result (np.ndarray): SLE metric
        """
        y_true, y_pred, n_out = self.get_processed_data(y_true, y_pred)
        return ru.calculate_squared_log_error(y_true, y_pred)

    EVS = explained_variance_score
    ME = max_error
    MBE = mean_bias_error
    MAE = mean_absolute_error
    MSE = mean_squared_error
    RMSE = root_mean_squared_error
    MSLE = mean_squared_log_error
    RMSLE = root_mean_squared_log_error
    MPL = mean_pinball_loss
    D2PS = d2_pinball_score
    MedAE = median_absolute_error
    MRE = MRB = mean_relative_bias = mean_relative_error
    MPE = mean_percentage_error
    MAPE = mean_absolute_percentage_error
    WAPE = weighted_absolute_percentage_error
    SMAPE = symmetric_mean_absolute_percentage_error
    SMAPE_NP = symmetric_mean_absolute_percentage_error_np
    SMAPE_S = symmetric_mean_absolute_percentage_error_simplified
    SMAPE_S_P = symmetric_mean_absolute_percentage_error_simplified_p
    MAAPE = mean_arctangent_absolute_percentage_error
    MASE = mean_absolute_scaled_error
    NSE = nash_sutcliffe_efficiency
    NNSE = normalized_nash_sutcliffe_efficiency
    WI = willmott_index
    R = PCC = pearson_correlation_coefficient
    CCC = concordance_correlation_coefficient
    AR = APCC = absolute_pearson_correlation_coefficient
    RSQ = R2S = pearson_correlation_coefficient_square
    CI = confidence_index
    COD = R2 = coefficient_of_determination
    ACOD = AR2 = adjusted_coefficient_of_determination
    DRV = deviation_of_runoff_volume
    KGE = kling_gupta_efficiency
    PCD = prediction_of_change_in_direction
    CE = cross_entropy
    KLD = kullback_leibler_divergence
    JSD = jensen_shannon_divergence
    VAF = variance_accounted_for
    RAE = relative_absolute_error
    RRSE = root_relative_squared_error
    A10 = a10_index
    A20 = a20_index
    A30 = a30_index
    NRMSE = normalized_root_mean_square_error
    RSE = residual_standard_error
    COV = covariance
    COR = correlation
    EC = efficiency_coefficient
    OI = overall_index
    CRM = coefficient_of_residual_mass
    NGINI = normalized_gini_coefficient
    RGINI = residual_gini_index

    RE = RB = single_relative_bias = single_relative_error
    AE = single_absolute_error
    SE = single_squared_error
    SLE = single_squared_log_error
