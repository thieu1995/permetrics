"""Evaluate the rule {tea, milk} -> {bread} in a collection of baskets."""

from permetrics import AssociationRuleMetric

baskets = [
    {"tea", "milk", "bread"}, {"milk", "bread"}, {"tea", "milk"},
    {"tea", "milk", "bread"}, {"coffee"}, set(),
]
metric = AssociationRuleMetric.from_transactions(baskets, {"tea", "milk"}, {"bread"})
print(metric.contingency_table())
print(metric.get_metrics_by_list_names(["SUP", "CONF", "LIFT", "LEV", "CONV"]))
