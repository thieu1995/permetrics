"""Evaluate recovery of a known subset under repeated resampling."""

from permetrics import FeatureSelectionMetric

metric = FeatureSelectionMetric(
    y_true=[1, 1, 0, 0], y_pred=[[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]],
)
print(metric.get_metrics_by_list_names(["PS", "RS", "FDR", "EMR", "HML"]))
print("F1 by run", metric.F1S(multi_output="raw_values"))
