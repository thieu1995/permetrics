PAR - Point-Adjusted Recall
===========================

How much of the anomalous duration is credited after adjustment?
Use ``point_adjusted_recall()`` or ``PAR()``.

.. math::

    \mathrm{PAR}_k = \frac{TP_k}{P}

Here P is the original number of anomalous samples. With k = 0, every hit event
earns full duration credit. Long events contribute proportionally more than short
ones. :doc:`ER` gives them equal weight.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.PAR(k=0), 4))  # 1.0

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
