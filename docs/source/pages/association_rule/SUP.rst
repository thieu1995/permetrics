SUP - Support
=============

Fraction of transactions containing both sides of the rule.
Use ``support()`` or ``SUP()``.

.. math::

    a

The occurrence vectors refer to the same transactions. The example contains three
joint occurrences out of ten.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.SUP(), 5))  # 0.3

See :doc:`../association_rule` for notation, input formats and edge cases.
