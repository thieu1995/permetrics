CE - Coverage Error
===================

How far down the ranking must a reader go to find all true labels?
Use ``coverage_error()`` or ``CE()``.

.. math::

    CE_i = |\{l:s_{il}\ge\min_{j\in Y_i}s_{ij}\}|

A sample with no relevant labels contributes zero. The last required label
includes its full tie group. Following `scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.coverage_error.html>`_,
the depth is one-based. The best possible mean equals the mean number of
true labels per sample.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0, 1]], [[0.9, 0.6, 0.3]])
    print(round(metric.CE(), 4))  # 3.0

See :doc:`../multilabel` for input formats, averaging and sample weights.
