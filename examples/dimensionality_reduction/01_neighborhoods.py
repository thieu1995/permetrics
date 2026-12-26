"""Check which neighborhoods survive a projection."""

from permetrics import DimensionalityReductionMetric

# Rows identify the same five items in both spaces. The projection swaps the order of items 2 and 3.
original = [[0, 0], [1, 0], [3, 0], [7, 0], [12, 0]]
embedding = [[0], [2], [1], [6], [12]]
metric = DimensionalityReductionMetric(original, embedding)

# At k=1 the first item's nearest neighbor changes. TW penalizes new neighbors and CT penalizes lost ones.
# Mass on the diagonal of the co-ranking matrix corresponds to preserved neighbor ranks.
for k in (1, 2):
    print("Neighbors", k, metric.get_metrics_by_dict({key: {"k": k} for key in ["TW", "CT", "QNX", "RNX"]}))
print("All scales", metric.AUC_RNX())
print("Co-ranking matrix", metric.co_ranking_matrix())
