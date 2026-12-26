"""Use a precomputed dissimilarity matrix and an embedding in coordinates."""

from scipy.spatial.distance import pdist, squareform

from permetrics import DimensionalityReductionMetric

# Start with four locations on a city grid. Manhattan distance counts blocks travelled in both directions.
distances = squareform(pdist([[1, 1], [2, 1], [0, 5], [2, 8]], metric="cityblock"))
metric = DimensionalityReductionMetric(
    distances, [[1], [2], [5], [8]], metric="precomputed", embedding_metric="euclidean",
)

# The embedding assigns one coordinate per location. DMAE measures mean absolute distance error in blocks.
# QNX instead measures how many original neighbors survive the projection.
print(metric.get_metrics_by_list_names(["DMAE", "DRMSE", "QNX", "NJS"]))
