APS - Average Precision
=======================

Summarize precision as recall increases across distinct score thresholds.
Use ``average_precision_score()`` or ``APS()``.

.. math::

    AP = \sum_t (R_t-R_{t-1})P_t

Equal scores enter together. By default AP is computed per label and then
averaged. With ``average="samples"``, AP on an empty target uses
``zero_division``. :doc:`LRAP` gives an empty target 1.
See `scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0], [0, 1]], [[0.9, 0.6], [0.2, 0.6]])
    print(round(metric.APS(), 4))  # 0.75

See :doc:`../multilabel` for input formats, averaging and sample weights.
