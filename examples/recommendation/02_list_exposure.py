"""Audit exposure across the full catalog, including items never shown."""

from permetrics import RecommendationMetric


metric = RecommendationMetric(y_pred=[["lamp", "rug"], ["lamp"], []], catalog=["lamp", "rug", "sofa", "desk"])
for k in (1, 2):
    print(k, metric.CC(k=k), metric.UC(k=k), metric.GINI(k=k), metric.ENT(k=k))
print(metric.PER())
