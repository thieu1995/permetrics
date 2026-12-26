ALLCONF - All Confidence
========================

Take the smaller of the two directional confidences.
Use ``all_confidence()`` or ``ALLCONF()``.

.. math::

    a/\max(x,y)

Here a, b and c denote joint, antecedent-only and consequent-only probabilities. The
itemsets can be exchanged without changing this score.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.ALLCONF(), 5))  # 0.6

See :doc:`../association_rule` for notation, input formats and edge cases.
