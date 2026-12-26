"""Contrast a uniform rescaling with genuine changes in neighbor order."""

import numpy as np

from permetrics import DimensionalityReductionMetric

x = np.array([[0, 0], [1, 0], [3, 0], [7, 0]])
for y in (x[:, :1] * 2, [[0], [2], [1], [6]]):
    metric = DimensionalityReductionMetric(x, y)
    print(metric.get_metrics_by_list_names(["NS", "SE", "PCC", "SCC", "TW"]))
