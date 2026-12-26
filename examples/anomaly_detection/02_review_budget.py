"""Rank anomalies when an analyst can inspect only three records."""

from permetrics import AnomalyDetectionMetric

metric = AnomalyDetectionMetric(
    y_true=[0, 0, 1, 1, 0, 0, 0, 1, 0, 0],
    y_pred=[0.3, 0.8, 0.7, 0.9, 0.4, 0.1, 0.3, 0.5, 0.1, 0.2],
)
budget = 3
print(metric.get_metrics_by_dict({name: {"k": budget} for name in ["PAK", "RAK", "F1K", "LIFT"]}))
# A partial ROC area emphasizes performance at low false positive rates.
print(metric.get_metrics_by_dict({"PAUC": {"max_fpr": 0.1}, "PRAUC": None, "APS": None}))
