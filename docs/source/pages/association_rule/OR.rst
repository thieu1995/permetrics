OR - Odds Ratio
===============

Compare the consequent odds with and without the antecedent.
Use ``odds_ratio()`` or ``OR()``.

.. math::

    ad/(bc)

The four cells a, b, c and d are relative frequencies. N is the total frequency
before normalization.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.OR(), 5))  # 6.0

See :doc:`../association_rule` for notation, input formats and edge cases.
