"""Two predictions locate the same target. Only the highest-scoring one can match it."""

from permetrics import ObjectDetectionMetric


truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
        "scores": [0.9, 0.8, 0.6]}
metric = ObjectDetectionMetric(truth, pred)
print(metric.get_metrics_by_list_names(["AP50", "AP75", "MAP", "AR1", "AR10"]))
for cutoff in (0.0, 0.7, 0.85):
    print(cutoff, metric.PS(score_threshold=cutoff), metric.RS(score_threshold=cutoff))
print(metric.box_iou(truth["boxes"], pred["boxes"]))
