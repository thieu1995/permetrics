"""Measure how much point adjustment changes the result."""

from permetrics import AnomalyDetectionMetric

# One alert inside a four-point event and one false alarm.
metric = AnomalyDetectionMetric([0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0, 1])
print("Original point F1", metric.F1S())
for percentage in [0, 10, 25, 50, 100]:
    print("PA cutoff in percent", percentage, "adjusted F1", metric.PAF1(k=percentage))
print("Mean over all percentage cutoffs", metric.AUPAF1())
