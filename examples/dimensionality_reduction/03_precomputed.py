"""Use a precomputed dissimilarity matrix and an embedding in coordinates."""

from scipy.spatial.distance import pdist, squareform

from permetrics import DimensionalityReductionMetric

distances = squareform(pdist([[1, 1], [2, 1], [0, 5], [2, 8]], metric="cityblock"))
metric = DimensionalityReductionMetric(
    distances, [[1], [2], [5], [8]], metric="precomputed", embedding_metric="euclidean",
)
print(metric.get_metrics_by_list_names(["DMAE", "DRMSE", "QNX", "NJS"]))
