"""Choose a foreground cutoff for a small probability map."""

from permetrics import SegmentationMetric

# In this 3 by 3 mask, 1 means foreground. Each score is the predicted probability for the same pixel.
target = [[0, 1, 1], [0, 1, 0], [0, 0, 0]]
scores = [[0.1, 0.4, 0.7], [0.1, 0.8, 0.55], [0.1, 0.1, 0.2]]
metric = SegmentationMetric(target, scores, threshold=0.5)

# At 0.5 there are two hits, one miss and one extra pixel. IoU is 2/4, while Dice is 4/6.
# Lowering the cutoff to 0.4 recovers the missed pixel, taking recall to 1.
print(metric.get_metrics_by_list_names(["DICE", "IOU", "PS", "RS"]))
print("Recall at 0.4", metric.RS(threshold=0.4))
print("Extra penalty for missed pixels", metric.TI(alpha=0.3, beta=0.7))
