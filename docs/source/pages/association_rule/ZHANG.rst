ZHANG - Zhang's Metric
======================

Normalize leverage by the largest possible directional departure.
Use ``zhangs_metric()`` or ``ZHANG()``.

.. math::

    \frac{a-xy}{\max(a(1-x),x(y-a))}

The example has marginal supports 0.4 and 0.5. Independence would give joint support
0.2, compared with the observed 0.3.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.ZHANG(), 5))  # 0.55556

See :doc:`../association_rule` for notation, input formats and edge cases.
