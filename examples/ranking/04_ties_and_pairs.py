"""Compare a tie at the first position under different evaluation rules."""

from permetrics import RankingMetric


metric = RankingMetric([0, 2, 1], [0.9, 0.9, 0.2])
print(metric.NDCG(k=1))  # 0.5, averaging gains within the tie.
print(metric.NDCG(k=1, ignore_ties=True))  # 0.0, using input order.
print(metric.MRR())  # 0.5, also using input order.

# OPA compares distinct grades. AUC uses binary relevance and rewards a tie by 0.5.
print(metric.get_metrics_by_list_names(["OPA", "AUC", "ARP", "KTAU", "SCC"]))
