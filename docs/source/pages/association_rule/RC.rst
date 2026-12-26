RC - Reverse Confidence
=======================

Probability of the antecedent given the consequent.
Use ``reverse_confidence()`` or ``RC()``.

.. math::

    a/y

The occurrence vectors refer to the same transactions. The example contains three
joint occurrences out of ten.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.RC(), 5))  # 0.6

See :doc:`../association_rule` for notation, input formats and edge cases.
