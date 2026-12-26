"""Evaluate sensors with different operating thresholds and importance."""

from permetrics import AnomalyDetectionMetric

# Each row is one timestamp. The columns are independent sensors with different score scales.
metric = AnomalyDetectionMetric(
    y_true=[[0, 1], [1, 1], [1, 0], [0, 0]],
    y_pred=[[0.2, 6], [0.7, 8], [0.7, 5], [0.1, 1]],
    threshold=[0.6, 7],
)

# Sensor 2 first reports 6, below its cutoff of 7, so its alarm is one sample late.
# Weights [1, 3] give its delay three times the influence of sensor 1's delay.
print("Confusion matrix per sensor", metric.CM())
print("F1 per sensor", metric.F1S())
print("Average event recall", metric.ER(multi_output="uniform_average"))
print("Weighted detection delay", metric.MTTD(multi_output=[1, 3]))
