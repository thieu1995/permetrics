"""Check which scores depend on the direction of a rule."""

from permetrics import AssociationRuleMetric

milk = [1, 1, 1, 0, 0, 0]
bread = [1, 1, 1, 0, 1, 1]
for left, right in [(milk, bread), (bread, milk)]:
    metric = AssociationRuleMetric(left, right)
    print(metric.get_metrics_by_list_names(["CONF", "AV", "COS", "JAC", "LIFT"]))
