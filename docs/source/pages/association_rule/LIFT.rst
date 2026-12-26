LIFT - Lift
===========

Compare the observed joint frequency with its value under independence.
Use ``lift()`` or ``LIFT()``.

.. math::

    a/(xy)

The example has marginal supports 0.4 and 0.5. Independence would give joint support
0.2, compared with the observed 0.3.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.LIFT(), 5))  # 1.5

See :doc:`../association_rule` for notation, input formats and edge cases.
