FBS - F-Beta Score
==================

Choose the trade-off between precision and recall.
Use ``fbeta_score()`` or ``FBS()``.

.. math::

    F_\beta = \frac{(1+\beta^2)TP}{(1+\beta^2)TP+FP+\beta^2FN}

Supply a finite, non-negative ``beta``. Zero gives precision, one gives
:doc:`F1S` and two gives :doc:`F2S`. The default is 1. See
`scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.FBS(beta=0.5, average="micro"), 4))  # 0.9091

See :doc:`../multilabel` for input formats, averaging and sample weights.
