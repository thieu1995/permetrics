"""Check which neighborhoods survive a projection."""

from permetrics import DimensionalityReductionMetric

original = [[0, 0], [1, 0], [3, 0], [7, 0], [12, 0]]
embedding = [[0], [2], [1], [6], [12]]
metric = DimensionalityReductionMetric(original, embedding)
for k in (1, 2):
    print("Neighbors", k, metric.get_metrics_by_dict({key: {"k": k} for key in ["TW", "CT", "QNX", "RNX"]}))
print("All scales", metric.AUC_RNX())
print("Co-ranking matrix", metric.co_ranking_matrix())
