"""Evaluate search results with graded and incomplete relevance judgments."""

from permetrics import RankingMetric

# The grades 3 and 2 are relevant, while 0 is irrelevant. The ideal ranking includes the missing document A.
# Document A is missing from the results. X has never been judged.
judgments = {"A": 3, "B": 2, "C": 0}
results = ["X", "B", "C"]
metric = RankingMetric(judgments, results, input_format="items")

# Precision counts X as a miss. BPREF skips X and gives no credit for A.

# Only B appears in the first two results. Raising the minimum grade to 3 leaves no retrieved hits.
print("Precision@2", metric.P(k=2))  # 0.5
print("BPREF", metric.BPREF())  # 0.5
print("NDCG@2", metric.NDCG(k=2))  # Ideal order starts with A, B.
print("MRR for grade 3", metric.MRR(relevance_threshold=3))  # 0.0
