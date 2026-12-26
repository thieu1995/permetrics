"""Evaluate sensors with different operating thresholds and importance."""

from permetrics import AnomalyDetectionMetric

metric = AnomalyDetectionMetric(
    y_true=[[0, 1], [1, 1], [1, 0], [0, 0]],
    y_pred=[[0.2, 6], [0.7, 8], [0.7, 5], [0.1, 1]],
    threshold=[0.6, 7],
)
print("Confusion matrix per sensor", metric.CM())
print("F1 per sensor", metric.F1S())
print("Average event recall", metric.ER(multi_output="uniform_average"))
print("Weighted detection delay", metric.MTTD(multi_output=[1, 3]))
