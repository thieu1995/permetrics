F2S - F2 Score
==============

Weight missed true labels more heavily than extra predicted labels.
Use ``f2_score()`` or ``F2S()``.

.. math::

    F_2 = \frac{5TP}{5TP+FP+4FN}

This is :doc:`FBS` with beta equal to 2. Compute the ratio for each
selected group before averaging. A zero denominator uses ``zero_division``.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.F2S(average="micro"), 4))  # 0.7143

See :doc:`../multilabel` for input formats, averaging and sample weights.
