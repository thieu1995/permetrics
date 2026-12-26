NS - Nogueira Stability
=======================

Correct the mean sample variance of feature inclusion for chance selection.
Use ``nogueira_stability()`` or ``NS()``.

.. math::

    1-\frac{d^{-1}\sum_j \frac{m}{m-1}f_j(1-f_j)}{\bar f(1-\bar f)}

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.NS(), 5))  # 0.33333

See :doc:`../feature_selection` for notation, input formats and edge cases.
