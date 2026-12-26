ZOL - Zero-One Loss
===================

Count samples with one or more incorrect decisions.
Use ``zero_one_loss()`` or ``ZOL()``.

.. math::

    \frac{1}{n}\sum_i \mathbf{1}\{Y_i\ne\hat Y_i\}

This is one minus :doc:`AS`. A row with several errors counts once.
Pass ``normalize=False`` for the count of mismatched sets. See
`scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.zero_one_loss.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.ZOL(), 4))  # 0.5

See :doc:`../multilabel` for input formats, averaging and sample weights.
