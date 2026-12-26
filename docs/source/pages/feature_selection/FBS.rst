FBS - F-beta Score
==================

Emphasize missed relevant features by choosing beta above one.
Use ``fbeta_score()`` or ``FBS()``.

.. math::

    \frac{(1+\beta^2)TP}{(1+\beta^2)TP+FP+\beta^2 FN}

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.FBS(), 5))  # 0.83333

See :doc:`../feature_selection` for notation, input formats and edge cases.
