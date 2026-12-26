FPR - False Positive Rate
=========================

Fraction of irrelevant features included by the selector.
Use ``false_positive_rate()`` or ``FPR()``.

.. math::

    FP/(FP+TN)

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.FPR(), 5))  # 0.16667

See :doc:`../feature_selection` for notation, input formats and edge cases.
