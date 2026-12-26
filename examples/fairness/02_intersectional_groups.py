"""Compare selection rates by pairs of attributes without outcome labels."""

from permetrics import FairnessMetric


groups = [["north", "A"], ["south", "A"], ["north", "B"], ["north", "B"]]
metric = FairnessMetric(y_pred=[0.6, 0.7, 0.2, 0.5], sensitive_features=groups, sample_weight=[1, 1, 2, 1])
for threshold in (0.2, 0.5, 0.7):
    print(threshold, metric.group_metrics(threshold=threshold), metric.DPD(threshold=threshold))
