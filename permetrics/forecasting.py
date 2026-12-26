"""Evaluate point, quantile, interval and distributional forecasts."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import forecasting_util as fu
from permetrics.utils.regressor_util import divide, validate_quantile_level


class ForecastingMetric(Evaluator):
    """Measure forecast accuracy on a held-out horizon, with one column per series.

    Args:
        y_true: Observations of shape (horizon,) or (horizon, series).
        y_pred: Matching point forecasts, or append a final axis for quantiles or ensemble members.
        y_train: Earlier observations in chronological order, required for scaled errors.
        m: Seasonal lag in observations. Use 1 for the nonseasonal naive baseline.
        y_benchmark: Aligned reference forecasts for relative errors or skill scores.
        quantiles: Increasing probability levels corresponding to the last forecast axis.
        lower: Lower prediction interval bounds with the same shape as y_true.
        upper: Upper prediction interval bounds with the same shape as y_true.
        sigma: Gaussian standard deviation, scalar or aligned with y_true.
        horizon_weight: Nonnegative relative weights for the held-out time steps.

    Method arguments override stored data for one call. Per-series scores accept
    multi_output="raw_values" (default), "uniform_average" or relative series
    weights. With force_finite=True, undefined ratios use finite_value before
    output averaging. OWA, WRMSSE, ES and VS always return one score.
    """

    SUPPORT = {
        "MAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "WAPE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "SMAPE": {"type": "min", "range": "[0, 200]", "best": "0"},
        "MDA": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MASE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MSSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RMSSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "WRMSSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RMAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RRMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MSESS": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "OWA": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MPL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MQL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MWQL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "QCE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "WIS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "PICP": {"type": "unknown", "range": "[0, 1]", "best": "1 - alpha"},
        "MPIW": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "PINAW": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "ACE": {"type": "unknown", "range": "[-1, 1]", "best": "0"},
        "IS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MSIS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "CRPS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "CRPSS": {"type": "max", "range": "(-inf, 1]", "best": "1"},
        "GCRPS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "NLL": {"type": "min", "range": "(-inf, +inf)", "best": "unknown"},
        "ES": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "VS": {"type": "min", "range": "[0, +inf)", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, *, y_train=None, m=1, y_benchmark=None, quantiles=None,
                 lower=None, upper=None, sigma=None, horizon_weight=None):
        super().__init__(y_true, y_pred)
        self.y_train = y_train
        self.m = m
        self.y_benchmark = y_benchmark
        self.quantiles = quantiles
        self.lower = lower
        self.upper = upper
        self.sigma = sigma
        self.horizon_weight = horizon_weight

    @classmethod
    def get_support(cls, name=None, verbose=True):
        """Return the optimization direction, range and best value for a short name or 'all'."""
        if name != "all" and name not in cls.SUPPORT:
            raise ValueError(f"ForecastingMetric doesn't support metric named: {name}")
        selected = cls.SUPPORT if name == "all" else {name: cls.SUPPORT[name]}
        if verbose:
            for key, value in selected.items():
                print(f"Metric {key}: {value}")
        return selected if name == "all" else selected[name]

    def _target(self, y_true):
        return fu.series(self.y_true if y_true is None else y_true, "y_true")

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return aligned 2D observations and point forecasts, and the number of series."""
        target = self._target(y_true)
        prediction = fu.series(self.y_pred if y_pred is None else y_pred, "y_pred", target.shape)
        return target, prediction, target.shape[1]

    def _weights(self, horizon_weight, target):
        return fu.weights(self.horizon_weight if horizon_weight is None else horizon_weight, "horizon_weight", len(target))

    def _scale(self, y_train, m, n_series, squared=False, trim_leading_zeros=False):
        return fu.seasonal_scale(self.y_train if y_train is None else y_train, n_series,
                                 self.m if m is None else m, squared, trim_leading_zeros)

    @staticmethod
    def _result(values, *, multi_output="raw_values", force_finite=True, finite_value=1e10):
        if force_finite:
            fallback = fu.real_array(finite_value, "finite_value")
            if fallback.ndim != 0:
                raise ValueError("finite_value must be a scalar.")
            values = np.where(np.isfinite(values), values, fallback)
        if isinstance(multi_output, str):
            if multi_output == "raw_values":
                return float(values[0]) if len(values) == 1 else values
            if multi_output == "uniform_average":
                return float(np.mean(values))
            raise ValueError("multi_output must be 'raw_values', 'uniform_average' or series weights.")
        if multi_output is None:
            raise ValueError("multi_output cannot be None.")
        return float(fu.average(values, fu.weights(multi_output, "multi_output", len(values))))

    def _point(self, metric, y_true, y_pred, *, horizon_weight=None, **kwargs):
        target, prediction, _ = self.get_processed_data(y_true, y_pred)
        weight = self._weights(horizon_weight, target)
        if metric == "SMAPE":
            score = fu.smape(target, prediction, weight)
        elif metric == "RMSE":
            score = np.sqrt(fu.average((target - prediction) ** 2, weight))
        else:
            score = fu.average(np.abs(target - prediction), weight)
            if metric == "WAPE":
                score = divide(score, fu.average(np.abs(target), weight))
        return self._result(score, **kwargs)

    def mean_absolute_error(self, y_true=None, y_pred=None, **kwargs):
        """Mean absolute error over the forecast horizon."""
        return self._point("MAE", y_true, y_pred, **kwargs)

    def root_mean_squared_error(self, y_true=None, y_pred=None, **kwargs):
        """Root of the horizon mean squared error, calculated separately per series."""
        return self._point("RMSE", y_true, y_pred, **kwargs)

    def weighted_absolute_percentage_error(self, y_true=None, y_pred=None, **kwargs):
        """Absolute error relative to total absolute demand, expressed as a ratio."""
        return self._point("WAPE", y_true, y_pred, **kwargs)

    def symmetric_mean_absolute_percentage_error(self, y_true=None, y_pred=None, **kwargs):
        """Mean symmetric percentage error in [0, 200], with a zero pair contributing zero."""
        return self._point("SMAPE", y_true, y_pred, **kwargs)

    def mean_directional_accuracy(self, y_true=None, y_pred=None, *, y_train=None, horizon_weight=None, **kwargs):
        """Fraction of direction matches relative to the preceding observation, including ties.

        Supply y_train to include the first step. Otherwise the first step is skipped.
        """
        target, prediction, n_series = self.get_processed_data(y_true, y_pred)
        weight = self._weights(horizon_weight, target)
        train = self.y_train if y_train is None else y_train
        if train is None:
            if len(target) < 2:
                raise ValueError("MDA needs y_train or at least two forecast steps.")
            previous, target, prediction = target[:-1], target[1:], prediction[1:]
            if weight is not None:
                weight = fu.weights(weight[1:], "horizon_weight", len(target))
        else:
            previous = np.vstack((fu.history(train, n_series)[-1], target[:-1]))
        matches = np.sign(target - previous) == np.sign(prediction - previous)
        return self._result(fu.average(matches, weight), **kwargs)

    def mean_absolute_scaled_error(self, y_true=None, y_pred=None, *, y_train=None, m=None, horizon_weight=None, **kwargs):
        """MAE divided by the in-sample seasonal naive MAE at lag m."""
        target, prediction, n_series = self.get_processed_data(y_true, y_pred)
        error = fu.average(np.abs(target - prediction), self._weights(horizon_weight, target))
        return self._result(divide(error, self._scale(y_train, m, n_series)), **kwargs)

    def _scaled_squared(self, y_true, y_pred, y_train, m, trim_leading_zeros, horizon_weight):
        target, prediction, n_series = self.get_processed_data(y_true, y_pred)
        scale = self._scale(y_train, m, n_series, squared=True, trim_leading_zeros=trim_leading_zeros)
        return divide(fu.average((target - prediction) ** 2, self._weights(horizon_weight, target)), scale)

    def mean_squared_scaled_error(self, y_true=None, y_pred=None, *, y_train=None, m=None, trim_leading_zeros=False, horizon_weight=None, **kwargs):
        """MSE relative to the historical lag-m mean squared difference."""
        score = self._scaled_squared(y_true, y_pred, y_train, m, trim_leading_zeros, horizon_weight)
        return self._result(score, **kwargs)

    def root_mean_squared_scaled_error(self, y_true=None, y_pred=None, *, y_train=None, m=None, trim_leading_zeros=False, horizon_weight=None, **kwargs):
        """Root of MSSE per series. Optionally start each history at its first nonzero value."""
        score = self._scaled_squared(y_true, y_pred, y_train, m, trim_leading_zeros, horizon_weight)
        return self._result(np.sqrt(score), **kwargs)

    def weighted_root_mean_squared_scaled_error(self, y_true=None, y_pred=None, *, series_weight=None, y_train=None, m=None,
                                                trim_leading_zeros=False, horizon_weight=None, force_finite=True, finite_value=1e10):
        """Average RMSSE with relative series weights. Supply pre-aggregated series for a hierarchy."""
        score = self._scaled_squared(y_true, y_pred, y_train, m, trim_leading_zeros, horizon_weight)
        output = "uniform_average" if series_weight is None else fu.real_array(series_weight, "series_weight")
        return self._result(np.sqrt(score), multi_output=output, force_finite=force_finite, finite_value=finite_value)

    def _reference(self, y_true, y_pred, y_benchmark, horizon_weight):
        target, prediction, _ = self.get_processed_data(y_true, y_pred)
        benchmark = fu.series(self.y_benchmark if y_benchmark is None else y_benchmark, "y_benchmark", target.shape)
        return target, prediction, benchmark, self._weights(horizon_weight, target)

    def relative_mean_absolute_error(self, y_true=None, y_pred=None, *, y_benchmark=None, horizon_weight=None, **kwargs):
        """Ratio of horizon MAEs for the forecast and its benchmark."""
        target, prediction, benchmark, weight = self._reference(y_true, y_pred, y_benchmark, horizon_weight)
        error = fu.average(np.abs(target - prediction), weight)
        return self._result(divide(error, fu.average(np.abs(target - benchmark), weight)), **kwargs)

    def _relative_mse(self, y_true, y_pred, y_benchmark, horizon_weight):
        target, prediction, benchmark, weight = self._reference(y_true, y_pred, y_benchmark, horizon_weight)
        return divide(fu.average((target - prediction) ** 2, weight), fu.average((target - benchmark) ** 2, weight))

    def relative_root_mean_squared_error(self, y_true=None, y_pred=None, *, y_benchmark=None, horizon_weight=None, **kwargs):
        """RMSE divided by the benchmark RMSE."""
        return self._result(np.sqrt(self._relative_mse(y_true, y_pred, y_benchmark, horizon_weight)), **kwargs)

    def mean_squared_error_skill_score(self, y_true=None, y_pred=None, *, y_benchmark=None, horizon_weight=None, finite_value=-1e10, **kwargs):
        """One minus the MSE ratio. Positive skill indicates improvement."""
        ratio = self._relative_mse(y_true, y_pred, y_benchmark, horizon_weight)
        return self._result(1 - ratio, finite_value=finite_value, **kwargs)

    def overall_weighted_average(self, y_true=None, y_pred=None, *, y_train=None, m=None, y_benchmark=None, horizon_weight=None,
                                 force_finite=True, finite_value=1e10):
        """M4 overall weighted average. Average each loss across series before taking ratios."""
        target, prediction, benchmark, weight = self._reference(y_true, y_pred, y_benchmark, horizon_weight)
        scale = self._scale(y_train, m, target.shape[1])

        def losses(forecast):
            mase = divide(fu.average(np.abs(target - forecast), weight), scale)
            return np.array([fu.smape(target, forecast, weight).mean(), mase.mean()])

        score = divide(losses(prediction), losses(benchmark)).mean()
        return self._result(np.array([score]), force_finite=force_finite, finite_value=finite_value)

    def mean_pinball_loss(self, y_true=None, y_pred=None, alpha=0.5, *, horizon_weight=None, **kwargs):
        """Asymmetric absolute loss for a single quantile in [0, 1]."""
        target, prediction, _ = self.get_processed_data(y_true, y_pred)
        loss = fu.pinball(target, prediction, validate_quantile_level(alpha))
        return self._result(fu.average(loss, self._weights(horizon_weight, target)), **kwargs)

    def _quantile(self, metric, y_true, y_pred, quantiles, *, horizon_weight=None, **kwargs):
        target = self._target(y_true)
        weight = self._weights(horizon_weight, target)
        prediction, levels = fu.quantile_grid(self.y_pred if y_pred is None else y_pred,
                                              self.quantiles if quantiles is None else quantiles, target.shape)
        if metric == "QCE":
            coverage = fu.average(target[..., None] <= prediction, weight)
            score = np.abs(coverage - levels).mean(axis=-1)
        else:
            loss = fu.pinball(target[..., None], prediction, levels)
            score = fu.average(loss.mean(axis=-1), weight)
            if metric == "MWQL":
                score = divide(2 * score, fu.average(np.abs(target), weight))
            elif metric == "WIS":
                # Complementary levels may be stored in single precision.
                if len(levels) < 3 or len(levels) % 2 == 0 or not np.allclose(levels + levels[::-1], 1, atol=1e-7, rtol=0):
                    raise ValueError("WIS needs a median and symmetric pairs of quantiles.")
                # With the Bracher et al. weights, WIS equals twice the mean pinball loss.
                score = 2 * score
        return self._result(score, **kwargs)

    def mean_quantile_loss(self, y_true=None, y_pred=None, quantiles=None, **kwargs):
        """Mean pinball loss across all supplied quantile levels and steps."""
        return self._quantile("MQL", y_true, y_pred, quantiles, **kwargs)

    def mean_weighted_quantile_loss(self, y_true=None, y_pred=None, quantiles=None, **kwargs):
        """Twice the mean quantile loss divided by mean absolute demand."""
        return self._quantile("MWQL", y_true, y_pred, quantiles, **kwargs)

    def quantile_calibration_error(self, y_true=None, y_pred=None, quantiles=None, **kwargs):
        """Mean absolute gap between empirical inclusive coverage and the nominal levels."""
        return self._quantile("QCE", y_true, y_pred, quantiles, **kwargs)

    def weighted_interval_score(self, y_true=None, y_pred=None, quantiles=None, **kwargs):
        """Weighted interval score for a median and paired central quantiles."""
        return self._quantile("WIS", y_true, y_pred, quantiles, **kwargs)

    def _interval(self, metric, y_true, lower, upper, *, alpha=0.05, y_train=None, m=None, horizon_weight=None):
        target = self._target(y_true)
        lo = fu.series(self.lower if lower is None else lower, "lower", target.shape)
        hi = fu.series(self.upper if upper is None else upper, "upper", target.shape)
        if np.any(lo > hi):
            raise ValueError("lower must not exceed upper.")
        weight = self._weights(horizon_weight, target)
        if metric == "PICP":
            return fu.average((lo <= target) & (target <= hi), weight)
        if metric in ("MPIW", "PINAW"):
            width = fu.average(hi - lo, weight)
            if metric == "MPIW":
                return width
            active = target if weight is None else target[weight > 0]
            return divide(width, np.ptp(active, axis=0))
        score = fu.average(fu.interval_score(target, lo, hi, alpha), weight)
        if metric == "MSIS":
            score = divide(score, self._scale(y_train, m, target.shape[1]))
        return score

    def prediction_interval_coverage_probability(self, y_true=None, lower=None, upper=None, *, horizon_weight=None, **kwargs):
        """Fraction of observations inside the closed interval, including either bound."""
        return self._result(self._interval("PICP", y_true, lower, upper, horizon_weight=horizon_weight), **kwargs)

    def mean_prediction_interval_width(self, y_true=None, lower=None, upper=None, *, horizon_weight=None, **kwargs):
        """Average width in the units of the observations."""
        return self._result(self._interval("MPIW", y_true, lower, upper, horizon_weight=horizon_weight), **kwargs)

    def prediction_interval_normalized_average_width(self, y_true=None, lower=None, upper=None, *, horizon_weight=None, **kwargs):
        """Mean width divided by the range of observations with positive weight."""
        return self._result(self._interval("PINAW", y_true, lower, upper, horizon_weight=horizon_weight), **kwargs)

    def average_coverage_error(self, y_true=None, lower=None, upper=None, alpha=0.05, *, horizon_weight=None, **kwargs):
        """Signed gap between observed coverage and nominal coverage (1 - alpha)."""
        coverage = self._interval("PICP", y_true, lower, upper, horizon_weight=horizon_weight)
        return self._result(coverage - (1 - fu.tail_probability(alpha)), **kwargs)

    def interval_score(self, y_true=None, lower=None, upper=None, alpha=0.05, *, horizon_weight=None, **kwargs):
        """Winkler score for a central interval with total tail probability alpha."""
        return self._result(self._interval("IS", y_true, lower, upper, alpha=alpha, horizon_weight=horizon_weight), **kwargs)

    def mean_scaled_interval_score(self, y_true=None, lower=None, upper=None, alpha=0.05, *, y_train=None, m=None, horizon_weight=None, **kwargs):
        """Winkler score scaled by the lag-m absolute error on y_train."""
        score = self._interval("MSIS", y_true, lower, upper, alpha=alpha, y_train=y_train, m=m, horizon_weight=horizon_weight)
        return self._result(score, **kwargs)

    def _ensemble(self, y_true, y_pred, horizon_weight):
        target = self._target(y_true)
        members = fu.forecasts(self.y_pred if y_pred is None else y_pred, "y_pred", target.shape)
        return target, members, self._weights(horizon_weight, target)

    def continuous_ranked_probability_score(self, y_true=None, y_pred=None, *, fair=False, horizon_weight=None, **kwargs):
        """Empirical CRPS, optionally with the fair correction for independent ensemble draws."""
        target, members, weight = self._ensemble(y_true, y_pred, horizon_weight)
        return self._result(fu.average(fu.ensemble_crps(target, members, fair), weight), **kwargs)

    def continuous_ranked_probability_skill_score(self, y_true=None, y_pred=None, *, y_benchmark=None, fair=False, horizon_weight=None, finite_value=-1e10, **kwargs):
        """One minus the ratio of mean CRPS values. Ensembles may differ in size."""
        target, members, weight = self._ensemble(y_true, y_pred, horizon_weight)
        reference = fu.forecasts(self.y_benchmark if y_benchmark is None else y_benchmark, "y_benchmark", target.shape)
        score = fu.average(fu.ensemble_crps(target, members, fair), weight)
        baseline = fu.average(fu.ensemble_crps(target, reference, fair), weight)
        return self._result(1 - divide(score, baseline), finite_value=finite_value, **kwargs)

    def _normal(self, y_true, y_pred, sigma, horizon_weight):
        target, mean, _ = self.get_processed_data(y_true, y_pred)
        scale = fu.real_array(self.sigma if sigma is None else sigma, "sigma")
        if scale.ndim:
            scale = fu.series(scale, "sigma", target.shape)
        if np.any(scale < 0):
            raise ValueError("sigma must be non-negative.")
        return target, mean, scale, self._weights(horizon_weight, target)

    def gaussian_continuous_ranked_probability_score(self, y_true=None, y_pred=None, sigma=None, *, horizon_weight=None, **kwargs):
        """Gaussian CRPS given means and standard deviations, allowing point masses."""
        target, mean, scale, weight = self._normal(y_true, y_pred, sigma, horizon_weight)
        return self._result(fu.average(fu.normal_crps(target, mean, scale), weight), **kwargs)

    def gaussian_negative_log_likelihood(self, y_true=None, y_pred=None, sigma=None, *, horizon_weight=None, **kwargs):
        """Mean negative Gaussian log density including the constant, in natural log units."""
        target, mean, scale, weight = self._normal(y_true, y_pred, sigma, horizon_weight)
        if np.any(scale == 0):
            raise ValueError("sigma must be positive for the Gaussian log score.")
        loss = 0.5 * (np.log(2 * np.pi) + ((target - mean) / scale) ** 2) + np.log(scale)
        return self._result(fu.average(loss, weight), **kwargs)

    def energy_score(self, y_true=None, y_pred=None, *, horizon_weight=None):
        """Joint Euclidean energy score with the same member order across series."""
        target, members, weight = self._ensemble(y_true, y_pred, horizon_weight)
        if target.shape[1] == 1:
            return float(fu.average(fu.ensemble_crps(target, members, fair=False), weight)[0])
        scores = [fu.energy_score(row, draws) for row, draws in zip(target, members)]
        return float(fu.average(np.array(scores), weight))

    def variogram_score(self, y_true=None, y_pred=None, p=0.5, *, horizon_weight=None):
        """Joint variogram score for at least two series, using all ordered pairs."""
        target, members, weight = self._ensemble(y_true, y_pred, horizon_weight)
        if target.shape[1] < 2:
            raise ValueError("VS needs at least two series.")
        if isinstance(p, bool) or not isinstance(p, (int, float, np.integer, np.floating)) or not 0 < p < 2:
            raise ValueError("p must be in (0, 2).")
        scores = [fu.variogram_score(row, draws, p) for row, draws in zip(target, members)]
        return float(fu.average(np.array(scores), weight))

    MAE = mean_absolute_error
    RMSE = root_mean_squared_error
    WAPE = weighted_absolute_percentage_error
    SMAPE = symmetric_mean_absolute_percentage_error
    MDA = mean_directional_accuracy
    MASE = mean_absolute_scaled_error
    MSSE = mean_squared_scaled_error
    RMSSE = root_mean_squared_scaled_error
    WRMSSE = weighted_root_mean_squared_scaled_error
    RMAE = RelMAE = relative_mean_absolute_error
    RRMSE = RelRMSE = relative_root_mean_squared_error
    MSESS = mean_squared_error_skill_score
    OWA = overall_weighted_average
    MPL = pinball_loss = mean_pinball_loss
    MQL = mean_quantile_loss
    MWQL = mean_weighted_quantile_loss
    QCE = mean_absolute_coverage_error = quantile_calibration_error
    WIS = weighted_interval_score
    PICP = prediction_interval_coverage_probability
    MPIW = mean_prediction_interval_width
    PINAW = prediction_interval_normalized_average_width
    ACE = average_coverage_error
    IS = winkler_score = interval_score
    MSIS = mean_scaled_interval_score
    CRPS = continuous_ranked_probability_score
    CRPSS = continuous_ranked_probability_skill_score
    GCRPS = CRPS_NORMAL = gaussian_continuous_ranked_probability_score
    NLL = GNLL = gaussian_negative_log_likelihood
    ES = energy_score
    VS = variogram_score
