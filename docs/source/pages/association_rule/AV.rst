AV - Added Value
================

Gain in confidence relative to the baseline consequent frequency.
Use ``added_value()`` or ``AV()``.

.. math::

    a/x-y

The example has marginal supports 0.4 and 0.5. Independence would give joint support
0.2, compared with the observed 0.3.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.AV(), 5))  # 0.25

See :doc:`../association_rule` for notation, input formats and edge cases.
