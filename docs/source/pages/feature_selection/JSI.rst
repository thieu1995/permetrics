JSI - Jaccard Similarity Index
==============================

Intersection over union of the selected and relevant feature sets.
Use ``jaccard_similarity_index()`` or ``JSI()``.

.. math::

    TP/(TP+FP+FN)

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.JSI(), 5))  # 0.77778

See :doc:`../feature_selection` for notation, input formats and edge cases.
