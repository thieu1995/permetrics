"""Channel layout, signal power, lag search and spectral measurements."""

import numpy as np
from scipy import signal
from scipy.linalg import norm

from permetrics.utils.data_util import check_number, reduce_rows


def channels(values, name, axis):
    """Align a real waveform or channel panel as (channels, samples)."""
    x = np.asarray(values)
    if not x.size or x.ndim not in (1, 2) or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite real vector or matrix.")
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or not -x.ndim <= axis < x.ndim:
        raise ValueError("axis must identify the sample dimension.")
    return np.atleast_2d(np.moveaxis(x.astype(float, copy=False), axis, -1))


def reduce_channels(values, multi_output):
    """Opposite infinite dB scores have an undefined average."""
    with np.errstate(invalid="ignore"):
        return reduce_rows(values, multi_output)


def relative(error, reference):
    """Relative norm with zero for exact reconstruction of a silent reference."""
    if reference == 0:
        return np.inf if error else 0.0
    return error / reference


def decibels(target, error):
    """Convert a ratio of amplitudes to dB without squaring or dividing them."""
    if error == 0:
        return np.inf
    if target == 0:
        return -np.inf
    return 20 * (np.log10(target) - np.log10(error))


def centered(x):
    """Remove a constant offset exactly even when the average has roundoff error."""
    return np.zeros_like(x) if np.ptp(x) == 0 else x - np.mean(x)


def distortion(x, y, metric):
    """Separate the projection onto the reference from distortion and gain error."""
    if metric == "SISNR":
        x, y = centered(x), centered(y)
    scale = norm(x)
    if not scale:
        return np.nan
    direction = x / scale
    amplitude = np.dot(y, direction)
    if metric == "SDSDR":
        return decibels(abs(amplitude), norm(x - y))
    if not np.any(y):
        return np.nan
    residual = norm(y - amplitude * direction)
    # A perfect gain change can leave a residual of a few units of roundoff.
    if residual <= 8 * np.finfo(float).eps * norm(y):
        return np.inf
    return decibels(abs(amplitude), residual)


def improvement(x, y, baseline, metric):
    """Compare two estimates on the same dB scale, retaining undefined differences."""
    if metric == "SNRI":
        if not np.any(x):
            return np.nan
        before, after = norm(x - baseline), norm(x - y)
        return np.nan if before == after == 0 else decibels(before, after)
    before = distortion(x, baseline, "SISDR")
    after = distortion(x, y, "SISDR")
    if np.isinf(before) and before == after:
        return np.nan
    return after - before


def correlation(x, y, metric, max_lag, sample_rate):
    """Find the strongest absolute correlation with positive lag for a delayed estimate."""
    if max_lag is None:
        max_lag = x.size - 1
    if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < 0:
        raise ValueError("max_lag must be a nonnegative integer.")
    rate = check_number(sample_rate, "sample_rate")
    if rate <= 0:
        raise ValueError("sample_rate must be positive.")
    a, b = norm(x), norm(y)
    if not a or not b:
        return np.nan if metric == "LAG" else 0.0
    if metric == "NCC":
        return np.clip(np.dot(y / b, x / a), -1, 1)
    lags = signal.correlation_lags(x.size, x.size)
    valid = np.abs(lags) <= max_lag
    values = np.abs(signal.correlate(y / b, x / a, mode="full")[valid])
    if metric == "PNCC":
        return min(1.0, values.max())
    if not np.any(values):
        return np.nan
    candidates = lags[valid][values == values.max()]
    return candidates[np.argmin(np.abs(candidates))] / rate


def frames(x, length, hop):
    """Extract full, overlapping sample windows with no padding."""
    if length is None:
        length = min(256, max(1, x.size // 2))
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or not 1 <= length <= x.size:
        raise ValueError("frame_length must be an integer between one and the signal length.")
    if hop is None:
        hop = max(1, length // 2)
    if isinstance(hop, bool) or not isinstance(hop, (int, np.integer)) or not 1 <= hop <= length:
        raise ValueError("hop_length must be a positive integer no larger than frame_length.")
    return np.lib.stride_tricks.sliding_window_view(x, length)[::hop]


def segmental_snr(x, y, length, hop, lower, upper):
    """Compute clipped SNR per unwindowed frame before taking its mean."""
    lower, upper = check_number(lower, "lower"), check_number(upper, "upper")
    if lower >= upper:
        raise ValueError("lower must be smaller than upper.")
    reference, prediction = frames(x, length, hop), frames(y, length, hop)
    scores = [decibels(norm(a), norm(a - b)) for a, b in zip(reference, prediction)]
    return np.mean(np.clip(scores, lower, upper))


def spectral_score(x, y, metric, length, hop, window, floor):
    """Compare one-sided short-time spectra using a periodic analysis window."""
    a, b = frames(x, length, hop), frames(y, length, hop)
    taper = signal.get_window(window, a.shape[1])
    first, second = np.fft.rfft(a * taper), np.fft.rfft(b * taper)
    if metric == "MSC":
        if len(a) < 2:
            raise ValueError("Coherence needs at least two frames.")
        cross = np.sum(first.conj() * second, axis=0)
        power = np.sum(np.abs(first) ** 2, axis=0) * np.sum(np.abs(second) ** 2, axis=0)
        active = power > 0
        if not active.any():
            return np.nan
        return np.clip(np.mean(np.abs(cross[active]) ** 2 / power[active]), 0, 1)
    ref, pred = np.abs(first), np.abs(second)
    if metric == "SC":
        return relative(norm(pred - ref), norm(ref))
    floor = check_number(floor, "floor")
    if floor <= 0:
        raise ValueError("floor must be positive.")
    difference = np.log(np.maximum(ref, floor)) - np.log(np.maximum(pred, floor))
    if metric == "LMD":
        return np.mean(np.abs(difference))
    return (20 / np.log(10)) * np.mean(np.sqrt(np.mean(difference ** 2, axis=1)))
