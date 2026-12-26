"""Relevance, list diversity and catalog coverage for two users."""

from permetrics import RecommendationMetric


metric = RecommendationMetric(
    [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
    catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
    item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
    baseline=[["b"], ["a", "c"]],
)
print(metric.get_metrics_by_list_names(["P", "R", "CC", "GINI", "NOV", "ILD", "SER"]))
for k in (1, 2):
    print(k, metric.get_metrics_by_dict({"MAP": {"k": k}, "NDCG": {"k": k}, "CC": {"k": k}}))
print(metric.R(multi_output="raw_values"))
