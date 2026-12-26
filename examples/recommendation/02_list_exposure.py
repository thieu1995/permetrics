"""Audit exposure across the full catalog, including items never shown."""

from permetrics import RecommendationMetric

# The three rows are users, including one with no recommendations. Sofa and desk still count in the catalog.
metric = RecommendationMetric(y_pred=[["lamp", "rug"], ["lamp"], []], catalog=["lamp", "rug", "sofa", "desk"])

# At k=1 only lamp appears, covering 1/4 of the catalog. At k=2 rug raises coverage to 1/2.
# User coverage remains 2/3 because the third user still sees nothing.
for k in (1, 2):
    print("k, catalog coverage, user coverage, Gini, entropy", k, metric.CC(k=k), metric.UC(k=k), metric.GINI(k=k), metric.ENT(k=k))
print("Personalization", metric.PER())
