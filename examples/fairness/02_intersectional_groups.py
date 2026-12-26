"""Compare selection rates by pairs of attributes without outcome labels."""

from permetrics import FairnessMetric

# A group is a region and service tier together. The third row represents two identical applications.
groups = [["north", "A"], ["south", "A"], ["north", "B"], ["north", "B"]]
metric = FairnessMetric(y_pred=[0.6, 0.7, 0.2, 0.5], sensitive_features=groups, sample_weight=[1, 1, 2, 1])

# At cutoff 0.5 only one of the three weighted north/B applications is selected. The other groups select all.
# DPD is the gap between the largest and smallest group selection rates at each cutoff.
for threshold in (0.2, 0.5, 0.7):
    print("Threshold, group rates, parity gap", threshold, metric.group_metrics(threshold=threshold), metric.DPD(threshold=threshold))
