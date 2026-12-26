"""Ignore unlabeled pixels while measuring two foreground classes."""

from permetrics import SegmentationMetric

metric = SegmentationMetric(
    [[0, 1, 1, 2], [0, 2, 2, 255]], [[0, 1, 2, 2], [0, 0, 2, 0]], ignore_index=255,
)
print("IoU per foreground class", metric.IOU(average=None))
print("Pixel accuracy including background", metric.PA())
print("Foreground Dice", metric.DICE())
print("Generalized Dice", metric.GDS())
