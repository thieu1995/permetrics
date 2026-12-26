"""Evaluate recovery of a known subset under repeated resampling."""

from permetrics import FeatureSelectionMetric

# The first two of four variables are relevant. Each prediction row is a separate fit, with 1 meaning selected.
metric = FeatureSelectionMetric(
    y_true=[1, 1, 0, 0], y_pred=[[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]],
)

# The second fit misses variable 2 and adds variable 3. Its F1 is 0.5, while the other fits score 1.
print(metric.get_metrics_by_list_names(["PS", "RS", "FDR", "EMR", "HML"]))
print("F1 by run", metric.F1S(multi_output="raw_values"))
