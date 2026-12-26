"""Compare two pairs of histograms at unevenly spaced positions."""

from permetrics import DistributionMetric

# Each row is a location. The three columns count delays of 0, 1 and 10 days, respectively.
metric = DistributionMetric(
    [[2, 1, 0], [1, 0, 1]], [[0, 1, 2], [0, 2, 0]], support=[0, 1, 10],
)

# Moving mass from 1 to 10 costs more than moving it from 0 to 1 under WD. TVD ignores this spacing.
# The first location contributes three quarters of the weighted distance.
print("Distance per row", metric.WD())
print("Weighted mean", metric.WD(multi_output=[3, 1]))
print("Unordered total variation", metric.TVD())
