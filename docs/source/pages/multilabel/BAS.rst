BAS - Balanced Accuracy
=======================

Give equal importance to finding positives and rejecting negatives.
Use ``balanced_accuracy_score()`` or ``BAS()``.

.. math::

    BA = \frac{1}{2}\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right)

The two components are :doc:`RS` and :doc:`SS`. Apply ``zero_division`` to
each missing component separately. The example has sensitivity 0.5 and
specificity 1. See :cite:`brodersen2010balanced`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1], [1], [0], [0]], [[1], [0], [0], [0]])
    print(round(metric.BAS(), 4))  # 0.75

See :doc:`../multilabel` for input formats, averaging and sample weights.
