IR - Imbalance Ratio
====================

Measure the imbalance of the two marginal supports relative to their union.
Use ``imbalance_ratio()`` or ``IR()``.

.. math::

    |x-y|/(a+b+c)

Here a, b and c denote joint, antecedent-only and consequent-only probabilities. The
itemsets can be exchanged without changing this score.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.IR(), 5))  # 0.16667

See :doc:`../association_rule` for notation, input formats and edge cases.
