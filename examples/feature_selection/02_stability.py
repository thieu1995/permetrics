"""Measure stability when the relevant features are unknown."""

from permetrics import FeatureSelectionMetric

# Three resampled fits select two of four variables each. No ground-truth mask is available.
metric = FeatureSelectionMetric(y_pred=[[1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 0, 1]])

# The first variable is always selected and the second never is. Stability measures reproducibility across fits.
# Nogueira stability also accepts fits that select different numbers of variables.
print("Inclusion frequency", metric.selection_frequency())
print(metric.get_metrics_by_list_names(["KI", "NS", "JS", "DS", "OS", "PSS"]))
print("Nogueira with unequal sizes", metric.NS(y_pred=[[1, 0, 0], [1, 1, 0], [1, 0, 1]]))
