"""Compare a reconstructed grayscale patch to the reference on a unit intensity scale."""

from permetrics import ImageQualityMetric


reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
metric = ImageQualityMetric(reference, reconstructed, data_range=1)
print(metric.get_metrics_by_list_names(["MSE", "PSNR", "SSIM", "DSSIM", "UQI"]))
print(metric.SSIM(gaussian_weights=True, use_sample_covariance=False))
print(metric.get_metrics_by_list_names(["MAE", "NRMSE", "NCC"]))
