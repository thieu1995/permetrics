COV - Coverage
==============

Antecedent frequency, also called the coverage of the rule.
Use ``coverage()`` or ``COV()``.

.. math::

    x=a+b

The occurrence vectors refer to the same transactions. The example contains three
joint occurrences out of ten.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.COV(), 5))  # 0.4

See :doc:`../association_rule` for notation, input formats and edge cases.
