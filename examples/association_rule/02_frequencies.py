"""Evaluate a large aggregated table without expanding individual transactions."""

from permetrics import AssociationRuleMetric

# For a rule A -> B, n11 counts both items, n10 only A, n01 only B and n00 neither.
metric = AssociationRuleMetric.from_counts(n11=3000, n10=1000, n01=2000, n00=4000)

# Of the 4,000 purchases containing A, 3,000 also have B. Confidence is 0.75. Reverse confidence is 0.60.
print(metric.get_metrics_by_list_names(["CONF", "RC", "KULC", "IR", "ZHANG"]))
print("Pearson statistic", metric.CHI2())
