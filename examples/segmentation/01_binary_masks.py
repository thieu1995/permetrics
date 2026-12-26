"""Choose a foreground cutoff for a small probability map."""

from permetrics import SegmentationMetric

target = [[0, 1, 1], [0, 1, 0], [0, 0, 0]]
scores = [[0.1, 0.4, 0.7], [0.1, 0.8, 0.55], [0.1, 0.1, 0.2]]
metric = SegmentationMetric(target, scores, threshold=0.5)
print(metric.get_metrics_by_list_names(["DICE", "IOU", "PS", "RS"]))
print("Recall at 0.4", metric.RS(threshold=0.4))
print("Extra penalty for missed pixels", metric.TI(alpha=0.3, beta=0.7))
