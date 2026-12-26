KULC - Kulczynski Index
=======================

Arithmetic mean of the two directional confidences.
Use ``kulczynski_index()`` or ``KULC()``.

.. math::

    \tfrac12(a/x+a/y)

Here a, b and c denote joint, antecedent-only and consequent-only probabilities. The
itemsets can be exchanged without changing this score.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.KULC(), 5))  # 0.675

See :doc:`../association_rule` for notation, input formats and edge cases.
