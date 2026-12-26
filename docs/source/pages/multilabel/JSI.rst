JSI - Jaccard Similarity Index
==============================

Compare the intersection and union of predicted and true labels.
Use ``jaccard_similarity_index()`` or ``JSI()``.

.. math::

    J = \frac{TP}{TP+FP+FN}

Use ``average="samples"`` for the mean set overlap. Shared absent labels
do not contribute. The overlap of two empty sets uses ``zero_division``.
See `scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.JSI(average="samples"), 4))  # 0.75

See :doc:`../multilabel` for input formats, averaging and sample weights.
