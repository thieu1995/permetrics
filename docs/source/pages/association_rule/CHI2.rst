CHI2 - Chi-Square
=================

Pearson chi-square statistic of the two-by-two table without continuity correction.
Use ``chi_square()`` or ``CHI2()``.

.. math::

    N\phi^2

The four cells a, b, c and d are relative frequencies. N is the total frequency
before normalization.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.CHI2(), 5))  # 1.66667

See :doc:`../association_rule` for notation, input formats and edge cases.
