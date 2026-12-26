"""Compare two policies on three tasks with different numbers of runs."""

from permetrics import ReinforcementMetric

# Columns are tasks and rows are independent runs. Larger scores are better on all three tasks.
scores = [[1, 2, 7], [1, 5, 10]]
baseline = [[0, 4, 6], [1, 3, 10], [2, 2, 9]]
metric = ReinforcementMetric(scores=scores, baseline=baseline, lower=0, upper=10)

# The anchors 0 and 10 set the normalization scale. IQM averages the middle half of scores.
# POI compares runs within each task and gives ties half credit.
print(metric.get_metrics_by_list_names(["MEAN", "MEDIAN", "IQM", "POI", "NS"]))
print("Fractions above each threshold", metric.PROFILE(thresholds=[0, 1, 3, 5, 10]))
