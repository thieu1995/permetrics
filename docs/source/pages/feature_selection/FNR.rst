FNR - False Negative Rate
=========================

Fraction of relevant features missed by the selector.
Use ``false_negative_rate()`` or ``FNR()``.

.. math::

    FN/(TP+FN)

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.FNR(), 5))  # 0.16667

See :doc:`../feature_selection` for notation, input formats and edge cases.
