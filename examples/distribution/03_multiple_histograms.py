"""Compare two pairs of histograms at unevenly spaced positions."""

from permetrics import DistributionMetric

metric = DistributionMetric(
    [[2, 1, 0], [1, 0, 1]], [[0, 1, 2], [0, 2, 0]], support=[0, 1, 10],
)
print("Distance per row", metric.WD())
print("Weighted mean", metric.WD(multi_output=[3, 1]))
print("Unordered total variation", metric.TVD())
