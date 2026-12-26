"""Compare probability errors before and after binning."""

from permetrics import CalibrationMetric

# For four orders, 1 means returned. Each probability predicts the chance of a return.
metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)

# The low bin contains 0.1 and 0.3. Their mean prediction is 0.2 but one of the two orders was returned.
# ECE averages the absolute gaps across bins. The final decomposition reproduces the binned Brier score.
print(metric.get_metrics_by_list_names(["ECE", "MCE", "BS", "BBS", "NLL"]))
frequency, confidence, counts = metric.calibration_curve(return_counts=True)
for f, c, n in zip(frequency, confidence, counts):
    print("Count, mean confidence, observed frequency", n, c, f)
print("Binned Brier score from decomposition", metric.REL() - metric.RES() + metric.UNC())
