"""Evaluate aligned signal reconstructions in the time and frequency domains."""

import numpy as np
from scipy.linalg import norm

from permetrics.evaluator import Evaluator
from permetrics.utils import signal_util as su
from permetrics.utils.data_util import check_number


class SignalMetric(Evaluator):
    """Compare real waveforms independently per channel.

    Args:
        y_true: Reference vector or matrix, samples first by default.
        y_pred: Aligned reconstructed samples in the same layout.
        axis: Sample dimension. Use -1 for channel-first panels.
        baseline: Aligned noisy signal for improvement measures.
        sample_rate: Samples per second for LAG. Omit to report samples.
        frame_length: Samples per frame, default half the signal up to 256.
        hop_length: Step between frames, default half the frame length.
        window: SciPy analysis window for spectral metrics, default "hann".
        multi_output: "raw_values" for separate channels, "uniform_average"
            or a vector of nonnegative channel weights.
    """

    SUPPORT = {
        "MAE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "RMSE": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "ESR": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "PRD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "PRDN": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "SNR": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "PSNR": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "SISDR": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "SISNR": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "SDSDR": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "SNRI": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "SISDRI": {"type": "max", "range": "[-inf, +inf]", "best": "+inf"},
        "SSNR": {"type": "max", "range": "[lower, upper]", "best": "upper"},
        "NCC": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "PNCC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "LAG": {"type": "unknown", "range": "(-inf, +inf)", "best": "0"},
        "SC": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "LSD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "LMD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MSC": {"type": "max", "range": "[0, 1]", "best": "1"},
    }

    def __init__(self, y_true=None, y_pred=None, *, axis=0, baseline=None, sample_rate=None, frame_length=None,
                 hop_length=None, window="hann", multi_output="raw_values"):
        super().__init__(y_true, y_pred)
        self.axis = axis
        self.baseline = baseline
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.window = window
        self.multi_output = multi_output

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return floating-point channels with samples on the last axis."""
        x = su.channels(self.y_true if y_true is None else y_true, "y_true", self.axis)
        y = su.channels(self.y_pred if y_pred is None else y_pred, "y_pred", self.axis)
        if x.shape != y.shape:
            raise ValueError("Reference and prediction must have matching channels and samples.")
        return x, y

    def _apply(self, function, y_true, y_pred, multi_output, *args):
        x, y = self.get_processed_data(y_true, y_pred)
        values = [function(a, b, *args) for a, b in zip(x, y)]
        return su.reduce_channels(values, self.multi_output if multi_output is None else multi_output)

    def _improvement(self, metric, y_true, y_pred, baseline, multi_output):
        x, y = self.get_processed_data(y_true, y_pred)
        noisy = su.channels(self.baseline if baseline is None else baseline, "baseline", self.axis)
        if noisy.shape != x.shape:
            raise ValueError("baseline must match the reference.")
        values = [su.improvement(a, b, c, metric) for a, b, c in zip(x, y, noisy)]
        return su.reduce_channels(values, self.multi_output if multi_output is None else multi_output)

    def _frames(self, frame_length, hop_length):
        return (self.frame_length if frame_length is None else frame_length,
                self.hop_length if hop_length is None else hop_length)

    def _spectrum(self, metric, y_true, y_pred, multi_output, frame_length, hop_length, window, floor=None):
        return self._apply(su.spectral_score, y_true, y_pred, multi_output, metric, *self._frames(frame_length, hop_length),
                           self.window if window is None else window, floor)

    def mean_absolute_error(self, y_true=None, y_pred=None, *, multi_output=None):
        """Mean absolute error in sample amplitude."""
        return self._apply(lambda x, y: np.mean(np.abs(x - y)), y_true, y_pred, multi_output)

    def mean_squared_error(self, y_true=None, y_pred=None, *, multi_output=None):
        """Mean squared error in sample amplitude."""
        return self._apply(lambda x, y: np.mean((x - y) ** 2), y_true, y_pred, multi_output)

    def root_mean_squared_error(self, y_true=None, y_pred=None, *, multi_output=None):
        """Root mean squared waveform error."""
        return self._apply(lambda x, y: norm(x - y) / np.sqrt(x.size), y_true, y_pred, multi_output)

    def error_to_signal_ratio(self, y_true=None, y_pred=None, *, multi_output=None):
        """Error energy relative to reference energy."""
        return self._apply(lambda x, y: su.relative(norm(x - y), norm(x)) ** 2, y_true, y_pred, multi_output)

    def percent_root_difference(self, y_true=None, y_pred=None, *, multi_output=None):
        """Root squared difference as a percentage of the reference norm."""
        return self._apply(lambda x, y: 100 * su.relative(norm(x - y), norm(x)), y_true, y_pred, multi_output)

    def normalized_percent_root_difference(self, y_true=None, y_pred=None, *, multi_output=None):
        """Percent root difference after removing the reference mean from the denominator."""
        return self._apply(lambda x, y: 100 * su.relative(norm(x - y), norm(su.centered(x))), y_true, y_pred, multi_output)

    def signal_to_noise_ratio(self, y_true=None, y_pred=None, *, multi_output=None):
        """Ratio of reference energy to reconstruction error energy in dB."""
        return self._apply(lambda x, y: su.decibels(norm(x), norm(x - y)), y_true, y_pred, multi_output)

    def peak_signal_to_noise_ratio(self, y_true=None, y_pred=None, *, peak=None, multi_output=None):
        """Peak signal-to-noise ratio in dB using a supplied peak or the reference absolute peak."""
        if peak is not None and check_number(peak, "peak") <= 0:
            raise ValueError("peak must be positive.")
        return self._apply(lambda x, y: su.decibels(np.max(np.abs(x)) if peak is None else peak, norm(x - y) / np.sqrt(x.size)),
                           y_true, y_pred, multi_output)

    def scale_invariant_signal_to_distortion_ratio(self, y_true=None, y_pred=None, *, multi_output=None):
        """Scale-invariant signal-to-distortion ratio in dB without mean removal."""
        return self._apply(su.distortion, y_true, y_pred, multi_output, "SISDR")

    def scale_invariant_signal_to_noise_ratio(self, y_true=None, y_pred=None, *, multi_output=None):
        """Scale-invariant signal-to-noise ratio in dB after centering both waveforms."""
        return self._apply(su.distortion, y_true, y_pred, multi_output, "SISNR")

    def scale_dependent_signal_to_distortion_ratio(self, y_true=None, y_pred=None, *, multi_output=None):
        """Scale-dependent signal-to-distortion ratio in dB using the unscaled error."""
        return self._apply(su.distortion, y_true, y_pred, multi_output, "SDSDR")

    def signal_to_noise_ratio_improvement(self, y_true=None, y_pred=None, *, baseline=None, multi_output=None):
        """Change in SNR in dB relative to an aligned noisy baseline."""
        return self._improvement("SNRI", y_true, y_pred, baseline, multi_output)

    def scale_invariant_signal_to_distortion_ratio_improvement(self, y_true=None, y_pred=None, *, baseline=None, multi_output=None):
        """Change in SI-SDR in dB relative to an aligned noisy baseline."""
        return self._improvement("SISDRI", y_true, y_pred, baseline, multi_output)

    def segmental_signal_to_noise_ratio(self, y_true=None, y_pred=None, *, frame_length=None, hop_length=None, lower=-10.0, upper=35.0, multi_output=None):
        """Mean frame SNR clipped to the interval from -10 to 35 dB by default."""
        return self._apply(su.segmental_snr, y_true, y_pred, multi_output, *self._frames(frame_length, hop_length), lower, upper)

    def normalized_cross_correlation(self, y_true=None, y_pred=None, *, multi_output=None):
        """Energy-normalized zero-lag cross-correlation without centering."""
        return self._apply(su.correlation, y_true, y_pred, multi_output, "NCC", 0, 1)

    def peak_normalized_cross_correlation(self, y_true=None, y_pred=None, *, max_lag=None, multi_output=None):
        """Largest absolute normalized cross-correlation within the lag limit."""
        return self._apply(su.correlation, y_true, y_pred, multi_output, "PNCC", max_lag, 1)

    def time_delay(self, y_true=None, y_pred=None, *, max_lag=None, sample_rate=None, multi_output=None):
        """Delay of the prediction relative to the reference in samples, or seconds given a sample rate."""
        rate = self.sample_rate if sample_rate is None else sample_rate
        return self._apply(su.correlation, y_true, y_pred, multi_output, "LAG", max_lag, 1 if rate is None else rate)

    def spectral_convergence(self, y_true=None, y_pred=None, *, frame_length=None, hop_length=None, window=None, multi_output=None):
        """Relative Frobenius error of short-time Fourier magnitudes."""
        return self._spectrum("SC", y_true, y_pred, multi_output, frame_length, hop_length, window)

    def log_spectral_distance(self, y_true=None, y_pred=None, *, frame_length=None, hop_length=None, window=None, floor=1e-10, multi_output=None):
        """Mean per-frame root mean squared distance between log spectra in dB."""
        return self._spectrum("LSD", y_true, y_pred, multi_output, frame_length, hop_length, window, floor)

    def log_magnitude_distance(self, y_true=None, y_pred=None, *, frame_length=None, hop_length=None, window=None, floor=1e-10, multi_output=None):
        """Mean absolute difference between natural log magnitudes."""
        return self._spectrum("LMD", y_true, y_pred, multi_output, frame_length, hop_length, window, floor)

    def magnitude_squared_coherence(self, y_true=None, y_pred=None, *, frame_length=None, hop_length=None, window=None, multi_output=None):
        """Mean magnitude-squared coherence across frequency bins powered by both signals."""
        return self._spectrum("MSC", y_true, y_pred, multi_output, frame_length, hop_length, window)

    MAE = mean_absolute_error
    MSE = mean_squared_error
    RMSE = root_mean_squared_error
    ESR = error_to_signal_ratio
    PRD = percentage_root_mean_square_difference = percent_root_difference
    PRDN = normalized_percent_root_difference
    SNR = signal_to_noise_ratio
    PSNR = peak_signal_to_noise_ratio
    SISDR = SI_SDR = scale_invariant_signal_to_distortion_ratio
    SISNR = SI_SNR = scale_invariant_signal_to_noise_ratio
    SDSDR = SD_SDR = scale_dependent_signal_to_distortion_ratio
    SNRI = signal_to_noise_ratio_improvement
    SISDRI = SI_SDRI = scale_invariant_signal_to_distortion_ratio_improvement
    SSNR = SEGSNR = segmental_snr = segmental_signal_to_noise_ratio
    NCC = normalized_cross_correlation
    PNCC = peak_normalized_cross_correlation
    LAG = delay = time_delay
    SC = spectral_convergence
    LSD = log_spectral_distance
    LMD = log_magnitude_distance
    MSC = magnitude_squared_coherence
