"""Relevance, list diversity and catalog coverage for two users."""

from permetrics import RecommendationMetric

# Each row is a user. The first list gives relevant items, the second ranked recommendations.
metric = RecommendationMetric(
    [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
    catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
    item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
    baseline=[["b"], ["a", "c"]],
)

# Item d is never shown, so full-list catalog coverage is 3/4. The first user receives only one of two relevant items.
# Popularity counts inform novelty, feature vectors determine diversity, and baseline lists define expected items.
print(metric.get_metrics_by_list_names(["P", "R", "CC", "GINI", "NOV", "ILD", "SER"]))
for k in (1, 2):
    print(k, metric.get_metrics_by_dict({"MAP": {"k": k}, "NDCG": {"k": k}, "CC": {"k": k}}))
print("Recall per user", metric.R(multi_output="raw_values"))
