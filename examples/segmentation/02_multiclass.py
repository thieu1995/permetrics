"""Ignore unlabeled pixels while measuring two foreground classes."""

from permetrics import SegmentationMetric

# Class 0 is background, 1 and 2 are objects and 255 marks a pixel the annotator could not label.
metric = SegmentationMetric(
    [[0, 1, 1, 2], [0, 2, 2, 255]], [[0, 1, 2, 2], [0, 0, 2, 0]], ignore_index=255,
)

# Seven pixels count toward accuracy. One class-1 pixel became class 2 and a class-2 pixel became background.
print("IoU per foreground class", metric.IOU(average=None))
print("Pixel accuracy including background", metric.PA())
print("Foreground Dice", metric.DICE())
print("Generalized Dice", metric.GDS())
