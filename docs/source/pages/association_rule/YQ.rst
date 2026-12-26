YQ - Yule's Q
=============

Express the cross-product association on a signed scale.
Use ``yules_q()`` or ``YQ()``.

.. math::

    (ad-bc)/(ad+bc)

The four cells a, b, c and d are relative frequencies. N is the total frequency
before normalization.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.YQ(), 5))  # 0.71429

See :doc:`../association_rule` for notation, input formats and edge cases.
