"""Two predictions locate the same target. Only the highest-scoring one can match it."""

from permetrics import ObjectDetectionMetric

# One image contains two objects. Boxes use [left, top, right, bottom] coordinates in pixels.
truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
        "scores": [0.9, 0.8, 0.6]}
metric = ObjectDetectionMetric(truth, pred)

# The second detection duplicates the first. The last covers half the second target, passing IoU 0.5 but failing 0.75.
# Raising the confidence cutoff above 0.8 removes the duplicate and also misses the second object.
print(metric.get_metrics_by_list_names(["AP50", "AP75", "MAP", "AR1", "AR10"]))
for cutoff in (0.0, 0.7, 0.85):
    print("Score cutoff, precision, recall", cutoff, metric.PS(score_threshold=cutoff), metric.RS(score_threshold=cutoff))
print("IoU matrix (targets by detections)", metric.box_iou(truth["boxes"], pred["boxes"]))
