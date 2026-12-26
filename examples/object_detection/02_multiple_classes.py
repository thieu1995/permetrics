"""Compare operating thresholds and per-class AP across two images."""

from permetrics import ObjectDetectionMetric


box = [1, 2, 4, 6]
truth = [{"boxes": [box], "labels": ["car"]}, {"boxes": [box], "labels": ["bike"]}]
pred = [{"boxes": [box], "labels": ["car"], "scores": [0.8]},
        {"boxes": [box], "labels": ["car"], "scores": [0.4]}]
metric = ObjectDetectionMetric(truth, pred, box_format="xywh")
print(metric.AP(average=None))
print(metric.PS(), metric.PS(score_threshold=0.5))
print(metric.RS(average=None))
