"""Full-reference metrics for aligned grayscale and multichannel images."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import image_quality_util as iq


class ImageQualityMetric(Evaluator):
    """Compare two aligned images without resampling or color conversion.

    Args:
        y_true: Reference image, two spatial axes and an optional channel axis.
        y_pred: Reconstruction with the same shape as the reference.
        data_range: Peak intensity span for PSNR and SSIM. Defaults to the
            unsigned reference range or one for unit-scale floating-point data.
        channel_axis: Channel dimension of three-dimensional inputs.
    """

    SUPPORT = {
        "MAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MAXE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "NAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "NRMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "PSNR": {"type": "max", "range": "(-inf, +inf]", "best": "+inf"},
        "SNR": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "NCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "UQI": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "SSIM": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "DSSIM": {"type": "min", "range": "[0, 1]", "best": "0"},
        "SAM": {"type": "min", "range": "[0, pi]", "best": "0"},
        "ERGAS": {"type": "min", "range": "[0, +inf)", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, *, data_range=None, channel_axis=-1):
        super().__init__(y_true, y_pred)
        self.data_range = data_range
        self.channel_axis = channel_axis

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return floating-point HWC images, adding a singleton grayscale channel."""
        return iq.images(self.y_true if y_true is None else y_true, self.y_pred if y_pred is None else y_pred, self.channel_axis)

    def _scaled(self, y_true, y_pred, data_range):
        reference = self.y_true if y_true is None else y_true
        x, y = self.get_processed_data(reference, y_pred)
        peak = iq.intensity_range(x, y, np.asarray(reference).dtype, self.data_range if data_range is None else data_range)
        return x, y, peak

    def mean_absolute_error(self, y_true=None, y_pred=None):
        """Mean absolute pixel error across all channels."""
        x, y = self.get_processed_data(y_true, y_pred)
        return float(np.mean(np.abs(x - y)))

    def mean_squared_error(self, y_true=None, y_pred=None):
        """Mean squared pixel error across all channels."""
        x, y = self.get_processed_data(y_true, y_pred)
        return float(np.mean((x - y) ** 2))

    def root_mean_squared_error(self, y_true=None, y_pred=None):
        """Root mean squared pixel error in the original intensity units."""
        x, y = self.get_processed_data(y_true, y_pred)
        return float(np.sqrt(np.mean((x - y) ** 2)))

    def maximum_absolute_error(self, y_true=None, y_pred=None):
        """Worst absolute error at any pixel and channel."""
        x, y = self.get_processed_data(y_true, y_pred)
        return float(np.max(np.abs(x - y)))

    def normalized_absolute_error(self, y_true=None, y_pred=None):
        """Absolute error relative to total absolute reference intensity."""
        x, y = self.get_processed_data(y_true, y_pred)
        return iq.relative(np.sum(np.abs(x - y)), np.sum(np.abs(x)))

    def normalized_root_mean_squared_error(self, y_true=None, y_pred=None):
        """Root mean squared error normalized by reference RMS intensity."""
        x, y = self.get_processed_data(y_true, y_pred)
        return iq.relative(np.linalg.norm(x - y), np.linalg.norm(x))

    def peak_signal_to_noise_ratio(self, y_true=None, y_pred=None, *, data_range=None):
        """Peak signal-to-noise ratio in decibels for the specified intensity range."""
        x, y, peak = self._scaled(y_true, y_pred, data_range)
        return iq.decibels(peak ** 2, np.mean((x - y) ** 2))

    def signal_to_noise_ratio(self, y_true=None, y_pred=None):
        """Signal-to-noise ratio in decibels relative to the reference energy."""
        x, y = self.get_processed_data(y_true, y_pred)
        return iq.decibels(np.sum(x ** 2), np.sum((x - y) ** 2))

    def normalized_cross_correlation(self, y_true=None, y_pred=None):
        """Zero-mean normalized cross-correlation over the flattened images."""
        x, y = self.get_processed_data(y_true, y_pred)
        if np.array_equal(x, y):
            return 1.0
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            return 0.0
        x, y = x - np.mean(x), y - np.mean(y)
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        return float(np.clip(np.sum(x * y) / denom, -1, 1)) if denom else 0.0

    def universal_quality_index(self, y_true=None, y_pred=None):
        """Global universal image quality index averaged over channels."""
        x, y = self.get_processed_data(y_true, y_pred)
        return iq.global_quality(x, y)

    def structural_similarity_index(self, y_true=None, y_pred=None, *, data_range=None, win_size=None, gaussian_weights=False, sigma=1.5, use_sample_covariance=True):
        """Mean structural similarity over valid local windows and channels."""
        x, y, peak = self._scaled(y_true, y_pred, data_range)
        return iq.local_similarity(x, y, peak, win_size, gaussian_weights, sigma, use_sample_covariance)

    def structural_dissimilarity(self, y_true=None, y_pred=None, *, data_range=None, win_size=None, gaussian_weights=False, sigma=1.5, use_sample_covariance=True):
        """Structural dissimilarity derived from the mean SSIM."""
        score = self.SSIM(y_true, y_pred, data_range=data_range, win_size=win_size, gaussian_weights=gaussian_weights,
                          sigma=sigma, use_sample_covariance=use_sample_covariance)
        return (1 - score) / 2

    def spectral_angle_mapper(self, y_true=None, y_pred=None):
        """Mean angle in radians between corresponding pixel spectra."""
        x, y = self.get_processed_data(y_true, y_pred)
        return iq.spectral_angle(x, y)

    def relative_global_dimensionless_error(self, y_true=None, y_pred=None, *, ratio=4.0):
        """Relative global synthesis error using the low-to-high pixel size ratio r."""
        x, y = self.get_processed_data(y_true, y_pred)
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("ratio must be positive and finite.")
        scale = np.mean(x, axis=(0, 1)) ** 2
        errors = np.mean((x - y) ** 2, axis=(0, 1))
        return float(100 / ratio * np.sqrt(np.mean([iq.relative(e, s) for e, s in zip(errors, scale)])))

    MAE = mean_absolute_error
    MSE = mean_squared_error
    RMSE = root_mean_squared_error
    MAXE = MAX = maximum_absolute_error
    NAE = normalized_absolute_error
    NRMSE = normalized_root_mean_squared_error
    PSNR = peak_signal_to_noise_ratio
    SNR = signal_to_noise_ratio
    NCC = normalized_cross_correlation
    UQI = UIQI = universal_quality_index
    SSIM = structural_similarity = structural_similarity_index
    DSSIM = structural_dissimilarity
    SAM = spectral_angle_mapper
    ERGAS = relative_global_dimensionless_error
