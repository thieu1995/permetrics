"""Contrast a uniform rescaling with genuine changes in neighbor order."""

import numpy as np

from permetrics import DimensionalityReductionMetric

# Each point lies on a line. First double its coordinate, then move two points past each other.
x = np.array([[0, 0], [1, 0], [3, 0], [7, 0]])

# Doubling distances preserves their ranks (SCC = 1) but changes their magnitudes. Stress detects that change.
for y in (x[:, :1] * 2, [[0], [2], [1], [6]]):
    metric = DimensionalityReductionMetric(x, y)
    print(metric.get_metrics_by_list_names(["NS", "SE", "PCC", "SCC", "TW"]))
