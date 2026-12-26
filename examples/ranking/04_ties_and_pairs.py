"""Compare a tie at the first position under different evaluation rules."""

from permetrics import RankingMetric

# Entries are aligned by document. The first two share score 0.9 but their relevance grades are 0 and 2.
metric = RankingMetric([0, 2, 1], [0.9, 0.9, 0.2])

# At rank one, the average gain is 1 against an ideal gain of 2. Stable input order puts grade 0 first.
print("NDCG@1 averaging ties", metric.NDCG(k=1))  # 0.5, averaging gains within the tie.
print("NDCG@1 in input order", metric.NDCG(k=1, ignore_ties=True))  # 0.0, using input order.
print("Mean reciprocal rank", metric.MRR())  # 0.5, also using input order.

# OPA compares distinct grades. AUC uses binary relevance and rewards a tie by 0.5.
print(metric.get_metrics_by_list_names(["OPA", "AUC", "ARP", "KTAU", "SCC"]))
