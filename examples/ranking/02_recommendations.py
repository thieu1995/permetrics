"""Evaluate short lists of ranked IDs, including an empty recommendation list."""

from permetrics import RankingMetric

# A position in either outer list is a user. An empty result for the third user gives reciprocal rank zero.
# Each user has a set of relevant products and an ordered list of recommendations.
relevant = [["tea", "milk", "bread"], ["apples"], ["rice"]]
retrieved = [["tea", "bread"], ["oranges", "apples"], []]
metric = RankingMetric(relevant, retrieved, input_format="items")

# For user two, apples appear at rank 2 and contribute 1/2 to MRR.
print(metric.get_metrics_by_list_names(["P", "R", "HR", "F1"], [{"k": 2}] * 4))
print("Reciprocal ranks", metric.MRR(multi_output="raw_values"))  # [1.  0.5 0. ]

# For the first user, two hits at the first two positions give AP@2 of
# 2/3 using all three relevant products, or 1 using min(2, 3).
print("AP@2 using all relevant items", metric.MAP(k=2, multi_output="raw_values"))
print("AP@2 with a capped denominator", metric.MAP(k=2, denominator="min", multi_output="raw_values"))
