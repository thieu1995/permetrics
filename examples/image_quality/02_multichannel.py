"""Compare two three-band images in channel-first layout."""

import numpy as np

from permetrics import ImageQualityMetric


reference = np.arange(3 * 12 * 12, dtype=float).reshape(3, 12, 12) / 432
reconstructed = reference.copy()
reconstructed[1] *= 0.8
metric = ImageQualityMetric(reference, reconstructed, data_range=1, channel_axis=0)
print(metric.SSIM(gaussian_weights=True, use_sample_covariance=False))
print(metric.SAM(), metric.ERGAS(ratio=2))
