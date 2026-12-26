AS - Subset Accuracy
====================

How often is the entire predicted set correct?
Use ``subset_accuracy_score()`` or ``AS()``.

.. math::

    \frac{1}{n}\sum_i \mathbf{1}\{Y_i=\hat Y_i\}

Both empty sets count as a match. Missing just one tag makes the whole
sample incorrect. Pass ``normalize=False`` for the count of exact matches.
See :cite:`zhang2014multilabel` and :doc:`HML`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.AS(), 4))  # 0.5

See :doc:`../multilabel` for input formats, averaging and sample weights.
