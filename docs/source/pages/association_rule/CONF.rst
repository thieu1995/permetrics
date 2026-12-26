CONF - Confidence
=================

Probability of the consequent given the antecedent.
Use ``confidence()`` or ``CONF()``.

.. math::

    a/x

The occurrence vectors refer to the same transactions. The example contains three
joint occurrences out of ten.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.CONF(), 5))  # 0.75

See :doc:`../association_rule` for notation, input formats and edge cases.
