HML - Hamming Loss
==================

Fraction of feature membership decisions that disagree with the reference.
Use ``hamming_loss()`` or ``HML()``.

.. math::

    (FP+FN)/d

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.HML(), 5))  # 0.16667

See :doc:`../feature_selection` for notation, input formats and edge cases.
