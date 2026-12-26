"""Compare probability errors before and after binning."""

from permetrics import CalibrationMetric


metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
print(metric.get_metrics_by_list_names(["ECE", "MCE", "BS", "BBS", "NLL"]))
frequency, confidence, counts = metric.calibration_curve(return_counts=True)
for f, c, n in zip(frequency, confidence, counts):
    print(n, c, f)
print(metric.REL() - metric.RES() + metric.UNC())
