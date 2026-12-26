GMS - Geometric Mean Score
==========================

Use the geometric mean of sensitivity and specificity.
Use ``g_mean_score()`` or ``GMS()``.

.. math::

    G = \sqrt{\frac{TP}{TP+FN}\cdot\frac{TN}{TN+FP}}

When either component is zero the score is zero. This measure penalizes
uneven performance across the two outcomes. See :doc:`BAS` and
`imbalanced-learn <https://imbalanced-learn.org/stable/references/generated/imblearn.metrics.geometric_mean_score.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1], [1], [0], [0]], [[1], [0], [0], [0]])
    print(round(metric.GMS(), 4))  # 0.7071

See :doc:`../multilabel` for input formats, averaging and sample weights.
