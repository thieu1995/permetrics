F1S - F1 Score
==============

Harmonic mean of feature recovery precision and recall.
Use ``f1_score()`` or ``F1S()``.

.. math::

    2TP/(2TP+FP+FN)

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.F1S(), 5))  # 0.83333

See :doc:`../feature_selection` for notation, input formats and edge cases.
