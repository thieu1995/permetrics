FPR - False Positive Rate
=========================

How often is a normal sample mistaken for an anomaly?
Use ``false_positive_rate()`` or ``FPR()``.

.. math::

    \mathrm{FPR} = \frac{FP}{FP+TN}

One of the four normal observations triggers an alert. The denominator counts normal
samples. To measure how many alerts are correct use :doc:`PS`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.FPR(), 4))  # 0.25

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
