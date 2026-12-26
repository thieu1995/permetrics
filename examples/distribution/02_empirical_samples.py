"""Compare two samples of different lengths on a common real-valued axis."""

from permetrics import DistributionMetric

metric = DistributionMetric.from_samples([1, 1, 1, 4, 10], [3, 3, 4, 9])
print("Observed positions", metric.support)
print(metric.get_metrics_by_list_names(["WD", "ED", "KS"]))
