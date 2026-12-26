CF - Certainty Factor
=====================

Normalize the confidence gain by the available improvement, following mlxtend.
Use ``certainty_factor()`` or ``CF()``.

.. math::

    \frac{a/x-y}{1-y}

The example has marginal supports 0.4 and 0.5. Independence would give joint support
0.2, compared with the observed 0.3.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.CF(), 5))  # 0.5

See :doc:`../association_rule` for notation, input formats and edge cases.
