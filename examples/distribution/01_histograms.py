"""Compare counts per bin using information and overlap measures."""

from permetrics import DistributionMetric

metric = DistributionMetric([50, 25, 25], [5, 5, 10], base=2)
print(metric.get_metrics_by_list_names(["KLD", "JSD", "JSDIST", "TVD", "HD"]))
print("Disjoint supports", metric.JSD([1, 0], [0, 1]))
print("Infinite KL", metric.KLD([1, 0], [0, 1]))
