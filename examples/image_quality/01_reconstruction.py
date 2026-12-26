"""Compare a reconstructed grayscale patch to the reference on a unit intensity scale."""

from permetrics import ImageQualityMetric

# The arrays contain corresponding pixel intensities from 0 to 1, so a change of 0.1 is 10% of the full range.
reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
metric = ImageQualityMetric(reference, reconstructed, data_range=1)

# Four pixels are 0.1 too dark. MSE is 4 * 0.1**2 / 9. Higher PSNR and SSIM indicate a closer reconstruction.
print(metric.get_metrics_by_list_names(["MSE", "PSNR", "SSIM", "DSSIM", "UQI"]))
print("Gaussian-weighted SSIM", metric.SSIM(gaussian_weights=True, use_sample_covariance=False))
print(metric.get_metrics_by_list_names(["MAE", "NRMSE", "NCC"]))
