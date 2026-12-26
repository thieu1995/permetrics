"""Compare two three-band images in channel-first layout."""

import numpy as np

from permetrics import ImageQualityMetric

# Shape (3, 12, 12) means three bands and a 12 by 12 grid. Only the middle band loses 20% of its intensity.
reference = np.arange(3 * 12 * 12, dtype=float).reshape(3, 12, 12) / 432
reconstructed = reference.copy()
reconstructed[1] *= 0.8
metric = ImageQualityMetric(reference, reconstructed, data_range=1, channel_axis=0)

# SSIM averages spatial similarity across bands. SAM measures the change in each pixel's spectral direction.
# The ERGAS ratio of 2 specifies a twofold difference in spatial resolution.
print("Gaussian-weighted SSIM", metric.SSIM(gaussian_weights=True, use_sample_covariance=False))
print("Spectral angle in radians and ERGAS", metric.SAM(), metric.ERGAS(ratio=2))
