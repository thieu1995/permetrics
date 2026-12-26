"""Check which scores depend on the direction of a rule."""

from permetrics import AssociationRuleMetric

# Each index is a basket. A 1 indicates that the item was bought. The left item is the condition.
milk = [1, 1, 1, 0, 0, 0]
bread = [1, 1, 1, 0, 1, 1]

# All three milk buyers bought bread. Only three of the five bread buyers bought milk.
# Confidence changes from 1 to 0.6 when we reverse the rule. Lift stays the same.
for left, right in [(milk, bread), (bread, milk)]:
    metric = AssociationRuleMetric(left, right)
    print(metric.get_metrics_by_list_names(["CONF", "AV", "COS", "JAC", "LIFT"]))
