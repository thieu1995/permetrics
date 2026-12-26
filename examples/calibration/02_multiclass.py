"""Compare top-label calibration with one-vs-rest classwise errors."""

from permetrics import CalibrationMetric


probabilities = [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6], [0.1, 0.1, 0.8]]
metric = CalibrationMetric([0, 2, 2, 2], probabilities, n_bins=2)
print(metric.calibration_curve(strategy="quantile", return_counts=True))
print(metric.get_metrics_by_list_names(["ECE", "SCE", "ACE", "BSS"]))
