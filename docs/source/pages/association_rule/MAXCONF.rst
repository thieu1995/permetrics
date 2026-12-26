MAXCONF - Max Confidence
========================

Take the larger of the two directional confidences.
Use ``max_confidence()`` or ``MAXCONF()``.

.. math::

    a/\min(x,y)

Here a, b and c denote joint, antecedent-only and consequent-only probabilities. The
itemsets can be exchanged without changing this score.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.MAXCONF(), 5))  # 0.75

See :doc:`../association_rule` for notation, input formats and edge cases.
