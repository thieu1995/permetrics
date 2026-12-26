"""Evaluate a large aggregated table without expanding individual transactions."""

from permetrics import AssociationRuleMetric

metric = AssociationRuleMetric.from_counts(n11=3000, n10=1000, n01=2000, n00=4000)
print(metric.get_metrics_by_list_names(["CONF", "RC", "KULC", "IR", "ZHANG"]))
print("Pearson statistic", metric.CHI2())
