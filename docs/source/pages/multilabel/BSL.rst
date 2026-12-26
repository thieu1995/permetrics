BSL - Brier Score Loss
======================

Measure the squared error of each label probability.
Use ``brier_score_loss()`` or ``BSL()``.

.. math::

    BSL_i = \frac{1}{L}\sum_{j=1}^{L}(p_{ij}-y_{ij})^2

Each label is scored as a separate binary event :cite:`glenn1950verification`.
The result averages labels and then samples. Probabilities must be in [0, 1]
and may sum to more than 1 within a row. See :doc:`BCE`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0]], [[0.9, 0.7, 0.2]])
    print(round(metric.BSL(), 4))  # 0.0467

See :doc:`../multilabel` for input formats, averaging and sample weights.
