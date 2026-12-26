"""Compare counts per bin using information and overlap measures."""

from permetrics import DistributionMetric

# The lists count visits to the same three categories on two days. The totals differ, so compare proportions.
metric = DistributionMetric([50, 25, 25], [5, 5, 10], base=2)

# The first category drops from 50% to 25% and the last grows from 25% to 50%. TVD is 0.25.
# With base 2, disjoint histograms have JSD of one bit. KL diverges when a required bin has zero mass.
print(metric.get_metrics_by_list_names(["KLD", "JSD", "JSDIST", "TVD", "HD"]))
print("Disjoint supports", metric.JSD([1, 0], [0, 1]))
print("Infinite KL", metric.KLD([1, 0], [0, 1]))
