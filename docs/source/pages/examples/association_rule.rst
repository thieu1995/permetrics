Association Rule Metrics
========================

Evaluate a rule from the counts of transactions containing both items, only the antecedent, only the consequent or neither.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric.from_counts(n11=3, n10=1, n01=2, n00=4)
    print(round(metric.CONF(), 4))  # 0.75
    print(round(metric.LIFT(), 4))  # 1.5

See :doc:`/pages/association_rule` for input options, formulas and examples.
