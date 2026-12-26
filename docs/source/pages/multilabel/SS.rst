SS - Specificity
================

How well does the model identify absent labels?
Use ``specificity_score()`` or ``SS()``.

.. math::

    TNR = \frac{TN}{TN+FP}

A label absent from two samples and correctly rejected twice has specificity
1. With no negative targets the score uses ``zero_division``. See
`TorchMetrics <https://lightning.ai/docs/torchmetrics/stable/classification/specificity.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1], [1], [0], [0]], [[1], [0], [0], [0]])
    print(round(metric.SS(), 4))  # 1.0

See :doc:`../multilabel` for input formats, averaging and sample weights.
