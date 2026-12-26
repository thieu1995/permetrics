PAK - Precision at K
====================

How many of the first k investigations find an anomaly?
Use ``precision_at_k()`` or ``PAK()``.

.. math::

    \mathrm{P@}k = H_k/k

Rank by anomaly score and let H be the number of positive labels in the first k
entries. Ties retain input order. Here the two highest scores belong to anomalies.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.PAK(k=2), 4))  # 1.0

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
