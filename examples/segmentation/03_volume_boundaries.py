"""Evaluate a one-slice shift in a volume with anisotropic voxel spacing."""

import numpy as np

from permetrics import SegmentationMetric

# Voxel axes are depth, height and width. A slice spans 3 mm in depth and each in-plane pixel spans 1 mm.
truth = np.zeros((8, 24, 24), dtype=bool)
truth[2:5, 6:18, 6:18] = True
prediction = np.roll(truth, 1, axis=0)
metric = SegmentationMetric(truth, prediction, spacing=(3, 1, 1))

# The object keeps the same volume after the shift. VS stays at 1 but the Hausdorff distance reaches 3 mm.
# NSD counts surface agreement within the selected physical tolerance.
print(metric.get_metrics_by_list_names(["HD", "HD95", "ASSD", "VS", "DICE"]))
for tolerance in [0, 1, 3]:
    print("Tolerance in mm", tolerance, metric.NSD(tolerance=tolerance))
