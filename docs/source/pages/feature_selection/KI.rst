KI - Kuncheva Index
===================

Measure chance-corrected overlap for equal-size selections with k features.
Use ``kuncheva_index()`` or ``KI()``.

.. math::

    \left\langle \frac{d r-k^2}{k(d-k)}\right\rangle

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.KI(), 5))  # 0.33333

See :doc:`../feature_selection` for notation, input formats and edge cases.
