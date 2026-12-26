"""Compare two samples of different lengths on a common real-valued axis."""

from permetrics import DistributionMetric

# Each list contains delivery times in days. Repeated observations retain their frequency.
metric = DistributionMetric.from_samples([1, 1, 1, 4, 10], [3, 3, 4, 9])

# WD measures how far probability mass moves in days. KS is the largest gap between cumulative proportions.
print("Observed positions", metric.support)
print(metric.get_metrics_by_list_names(["WD", "ED", "KS"]))
