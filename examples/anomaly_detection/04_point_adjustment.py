"""Measure how much point adjustment changes the result."""

from permetrics import AnomalyDetectionMetric

# Think of seven readings from one sensor. The first list marks the outage and the second marks alarms.
# One alert inside a four-point event and one false alarm.
metric = AnomalyDetectionMetric([0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0, 1])

# The alarm covers 25% of the event. Adjustment requires coverage strictly above the cutoff, so k=25 leaves F1 unchanged.
print("Original point F1", metric.F1S())
for percentage in [0, 10, 25, 50, 100]:
    print("PA cutoff in percent", percentage, "adjusted F1", metric.PAF1(k=percentage))
print("Mean over all percentage cutoffs", metric.AUPAF1())
