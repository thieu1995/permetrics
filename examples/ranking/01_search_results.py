"""Compare two search systems on the same queries and candidate sets."""

from permetrics import RankingMetric

# A higher predicted score moves a document toward the top. k=2 restricts evaluation to the first two results.
# Relevance ranges from 0 (irrelevant) to 3 (highly relevant).
# Each row holds the candidates for one query in a fixed order.
grades = [[3, 0, 1], [0, 2, 0, 1]]
baseline = [[0.5, 0.9, 0.3], [0.2, 0.1, 0.4, 0.8]]
reranker = [[0.9, 0.5, 0.3], [0.1, 0.7, 0.3, 0.8]]

metric = RankingMetric(grades, baseline)

# The first useful result moves from rank 2 to rank 1 on query one. Query two already starts with a hit.
print("Baseline MRR", metric.mean_reciprocal_rank())  # 0.75
print("Reranked MRR", metric.MRR(y_pred=reranker))  # 1.0

for name, scores in [("Baseline", baseline), ("Reranked", reranker)]:
    evaluator = RankingMetric(grades, scores)
    print(name, evaluator.get_metrics_by_dict({
        "HR": {"k": 1},
        "MAP": {"k": 2},
        "NDCG": {"k": 2, "gain": "exponential"},
        "ERR": {"max_grade": 3},
    }))
    print("Recall for each query", evaluator.R(k=2, multi_output="raw_values"))
    print("Recall weighted by traffic", evaluator.R(k=2, multi_output=[80, 20]))
