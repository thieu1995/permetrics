FNR - False Negative Rate
=========================

How often does the detector miss an anomalous sample?
Use ``false_negative_rate()`` or ``FNR()``.

.. math::

    \mathrm{FNR} = \frac{FN}{FN+TP}

Half the anomalous samples are missed. With anomalies present, this is one minus
:doc:`RS`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.FNR(), 4))  # 0.5

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
