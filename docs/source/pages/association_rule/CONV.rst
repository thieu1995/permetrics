CONV - Conviction
=================

Compare the expected and observed frequencies of counterexamples.
Use ``conviction()`` or ``CONV()``.

.. math::

    x(1-y)/b

The example has marginal supports 0.4 and 0.5. Independence would give joint support
0.2, compared with the observed 0.3.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.CONV(), 5))  # 2.0

See :doc:`../association_rule` for notation, input formats and edge cases.
