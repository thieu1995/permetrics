"""Measure stability when the relevant features are unknown."""

from permetrics import FeatureSelectionMetric

metric = FeatureSelectionMetric(y_pred=[[1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 0, 1]])
print("Inclusion frequency", metric.selection_frequency())
print(metric.get_metrics_by_list_names(["KI", "NS", "JS", "DS", "OS", "PSS"]))
print("Nogueira with unequal sizes", metric.NS(y_pred=[[1, 0, 0], [1, 1, 0], [1, 0, 1]]))
