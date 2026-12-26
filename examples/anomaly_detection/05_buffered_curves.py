"""Evaluate an alarm one sample before the labeled event."""

from permetrics import AnomalyDetectionMetric

metric = AnomalyDetectionMetric(
    [0, 0, 0, 1, 1, 0, 0, 0],
    [0.1, 0.3, 0.9, 0.5, 0.2, 0.1, 0.2, 0.1],
)
for width in [0, 2, 4]:
    print("Buffer width", width, metric.RAUCROC(buffer_size=width), metric.RAUCPR(buffer_size=width))
print(metric.get_metrics_by_dict({"VUSROC": {"max_buffer_size": 4}, "VUSPR": {"max_buffer_size": 4}}))
