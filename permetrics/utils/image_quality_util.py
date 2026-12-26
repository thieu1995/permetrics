"""Full-reference image validation, intensity scaling and local statistics."""

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter


def images(y_true, y_pred, channel_axis):
    """Align equally shaped images in floating-point HWC order before arithmetic."""
    x, y = np.asarray(y_true), np.asarray(y_pred)
    if x.shape != y.shape or x.ndim not in (2, 3) or not x.size:
        raise ValueError("Provide two nonempty images of equal shape, with two or three axes.")
    if any(a.dtype.kind not in "biuf" or not np.isfinite(a).all() for a in (x, y)):
        raise ValueError("Image values must be finite real numbers.")
    if x.ndim == 2:
        x, y = x[..., None], y[..., None]
    else:
        if not isinstance(channel_axis, (int, np.integer)) or not -3 <= channel_axis <= 2:
            raise ValueError("Specify a valid channel_axis for 3D images.")
        x, y = np.moveaxis(x, channel_axis, -1), np.moveaxis(y, channel_axis, -1)
    return x.astype(float), y.astype(float)


def intensity_range(x, y, dtype, data_range):
    """Infer unsigned reference range or unit range, otherwise require an explicit peak."""
    if data_range is None:
        if dtype.kind == "u":
            return float(np.iinfo(dtype).max)
        if min(x.min(), y.min()) >= 0 and max(x.max(), y.max()) <= 1:
            return 1.0
        raise ValueError("Specify data_range for images outside [0, 1] without an unsigned reference dtype.")
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive and finite.")
    return float(data_range)


def relative(error, scale):
    """Use zero for exact reconstruction and infinity for other zero-scale cases."""
    return float(error / scale) if scale else (np.inf if error else 0.0)


def decibels(signal, error):
    """Return a power ratio in dB, with positive infinity on exact reconstruction."""
    if not error:
        return np.inf
    return float(10 * np.log10(signal / error)) if signal else -np.inf


def global_quality(x, y):
    """Combine luminance and covariance factors using one window per channel."""
    a, b = x.mean(axis=(0, 1)), y.mean(axis=(0, 1))
    u, v = x - a, y - b
    # Avoid spurious variance from roundoff in the mean of a flat channel.
    u[..., np.ptp(x, axis=(0, 1)) == 0] = 0
    v[..., np.ptp(y, axis=(0, 1)) == 0] = 0
    denom = a ** 2 + b ** 2
    lum = np.divide(2 * a * b, denom, out=np.ones_like(a), where=denom != 0)
    denom = np.sum(u ** 2 + v ** 2, axis=(0, 1))
    structure = np.divide(2 * np.sum(u * v, axis=(0, 1)), denom, out=np.ones_like(a), where=denom != 0)
    return float(np.mean(lum * structure))


def spectral_angle(x, y):
    """Use zero for two dark pixels and a right angle for one dark pixel."""
    norms = np.linalg.norm(x, axis=2) * np.linalg.norm(y, axis=2)
    same = np.all(x == y, axis=2)
    cosine = np.divide(np.sum(x * y, axis=2), norms, out=np.zeros_like(norms), where=norms != 0)
    return float(np.mean(np.where(same, 0, np.arccos(np.clip(cosine, -1, 1)))))


def local_similarity(x, y, peak, win_size, gaussian_weights, sigma, use_sample_covariance):
    """Mean SSIM, filtering spatial axes only and discarding padded borders."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite.")
    short = min(x.shape[:2])
    if win_size is None:
        default = 2 * int(3.5 * sigma + 0.5) + 1 if gaussian_weights else 7
        win_size = min(default, short - (short + 1) % 2)
    if not isinstance(win_size, (int, np.integer)) or win_size < 3 or win_size % 2 != 1 or win_size > short:
        raise ValueError("win_size must be odd, at least 3 and fit both spatial dimensions.")
    radius = win_size // 2

    def smooth(a):
        if gaussian_weights:
            # A zero sigma on the channel axis keeps the bands independent on SciPy 1.10+.
            return gaussian_filter(a, sigma=(sigma, sigma, 0), radius=radius)
        return uniform_filter(a, size=(win_size, win_size, 1))

    a, b = smooth(x), smooth(y)
    factor = win_size ** 2 / (win_size ** 2 - 1) if use_sample_covariance else 1.0
    vx, vy = factor * (smooth(x * x) - a * a), factor * (smooth(y * y) - b * b)
    cov = factor * (smooth(x * y) - a * b)
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    scores = ((2 * a * b + c1) * (2 * cov + c2)) / ((a * a + b * b + c1) * (vx + vy + c2))
    return float(np.clip(scores[radius:-radius, radius:-radius].mean(), -1, 1))
