"""Compare operating thresholds and per-class AP across two images."""

from permetrics import ObjectDetectionMetric

# Each dictionary describes one image. xywh means [left, top, width, height] in pixels.
box = [1, 2, 4, 6]
truth = [{"boxes": [box], "labels": ["car"]}, {"boxes": [box], "labels": ["bike"]}]
pred = [{"boxes": [box], "labels": ["car"], "scores": [0.8]},
        {"boxes": [box], "labels": ["car"], "scores": [0.4]}]
metric = ObjectDetectionMetric(truth, pred, box_format="xywh")

# The second box is correctly located but calls a bike a car. Filtering at 0.5 removes this false car detection.
# The bike remains undetected, so its class recall stays zero.
print("AP by class", metric.AP(average=None))
print("Precision before and after the 0.5 cutoff", metric.PS(), metric.PS(score_threshold=0.5))
print("Recall by class", metric.RS(average=None))
