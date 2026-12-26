CS - Consequent Support
=======================

Baseline frequency of the consequent across transactions.
Use ``consequent_support()`` or ``CS()``.

.. math::

    y=a+c

The occurrence vectors refer to the same transactions. The example contains three
joint occurrences out of ten.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.CS(), 5))  # 0.5

See :doc:`../association_rule` for notation, input formats and edge cases.
