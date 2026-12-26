"""Evaluate DBSCAN with DBCVI and optionally compare against hdbscan."""

# The two arcs are noisy clusters. DBSCAN labels isolated points -1 and DBCVI counts them only in the overall denominator.
# Larger scores indicate stronger density separation. The per-cluster scores show which arc is harder to isolate.
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

from permetrics import ClusteringMetric


X, _ = make_moons(n_samples=500, noise=0.07, random_state=42)
labels = DBSCAN(eps=0.14, min_samples=5).fit_predict(X)
metric = ClusteringMetric(X=X, y_pred=labels)
score, per_cluster = metric.DBCVI(return_type="both")
print("DBCV", score)
print("Per-cluster scores", per_cluster)

# Optional third-party comparisons and visualization need hdbscan and matplotlib.
try:
    from hdbscan.validity import validity_index
except ImportError:
    print("Install hdbscan to compare the global score.")
else:
    print("hdbscan", validity_index(X, labels))

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("Install matplotlib to display the clustering.")
else:
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", edgecolor="k", s=50)
    plt.title(f"DBSCAN clustering (DBCV {score:.4f})")
    if plt.get_backend().lower() == "agg":
        plt.close()
    else:
        plt.show()
