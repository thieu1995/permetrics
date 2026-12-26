"""Evaluate the rule {tea, milk} -> {bread} in a collection of baskets."""

from permetrics import AssociationRuleMetric

# Each set is one checkout, including the empty transaction. A customer must buy both tea and milk to qualify.
baskets = [
    {"tea", "milk", "bread"}, {"milk", "bread"}, {"tea", "milk"},
    {"tea", "milk", "bread"}, {"coffee"}, set(),
]
metric = AssociationRuleMetric.from_transactions(baskets, {"tea", "milk"}, {"bread"})

# Three baskets qualify and two also contain bread. Support is 2/6 and confidence is 2/3.
# Bread occurs in half of all baskets, so lift is (2/3) / (1/2), about 1.33.
print("Basket counts", metric.contingency_table())
print(metric.get_metrics_by_list_names(["SUP", "CONF", "LIFT", "LEV", "CONV"]))
