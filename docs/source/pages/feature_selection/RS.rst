RS - Recall Score
=================

Fraction of relevant features recovered by the selector.
Use ``recall_score()`` or ``RS()``.

.. math::

    TP/(TP+FN)

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.RS(), 5))  # 0.83333

See :doc:`../feature_selection` for notation, input formats and edge cases.
