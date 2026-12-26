PSS - Pearson Stability
=======================

Average the Pearson correlation between pairs of selection indicators.
Use ``pearson_stability()`` or ``PSS()``.

.. math::

    \left\langle\frac{dr-ab}{\sqrt{a(d-a)b(d-b)}}\right\rangle

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.PSS(), 5))  # 0.33333

See :doc:`../feature_selection` for notation, input formats and edge cases.
