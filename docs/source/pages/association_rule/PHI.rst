PHI - Phi Coefficient
=====================

Pearson correlation of the two binary occurrence indicators.
Use ``phi_coefficient()`` or ``PHI()``.

.. math::

    \frac{ad-bc}{\sqrt{x(1-x)y(1-y)}}

The four cells a, b, c and d are relative frequencies. N is the total frequency
before normalization.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.PHI(), 5))  # 0.40825

See :doc:`../association_rule` for notation, input formats and edge cases.
