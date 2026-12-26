AS - Accuracy
=============

What fraction of all samples receive the correct label?
Use ``accuracy_score()`` or ``AS()``.

.. math::

    \mathrm{AS} = (TP+TN)/N

Five of eight decisions are correct. A detector that rarely alerts can have high
accuracy on a stream with few anomalies. Inspect :doc:`RS` and :doc:`FPR` alongside
it.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.AS(), 4))  # 0.625

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
