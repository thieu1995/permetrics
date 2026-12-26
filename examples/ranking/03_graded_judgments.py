"""Evaluate search results with graded and incomplete relevance judgments."""

from permetrics import RankingMetric


# Document A is missing from the results. X has never been judged.
judgments = {"A": 3, "B": 2, "C": 0}
results = ["X", "B", "C"]
metric = RankingMetric(judgments, results, input_format="items")

# Precision counts X as a miss. BPREF skips X and gives no credit for A.
print(metric.P(k=2))  # 0.5
print(metric.BPREF())  # 0.5
print(metric.NDCG(k=2))  # Ideal order starts with A, B.
print(metric.MRR(relevance_threshold=3))  # 0.0
