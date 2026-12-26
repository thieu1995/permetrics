FDR - False Discovery Rate
==========================

False discovery proportion per run, averaged across runs by default.
Use ``false_discovery_rate()`` or ``FDR()``.

.. math::

    FP/(TP+FP)

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.FDR(), 5))  # 0.16667

See :doc:`../feature_selection` for notation, input formats and edge cases.
