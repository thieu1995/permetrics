PAP - Point-Adjusted Precision
==============================

How many adjusted alert points lie inside true events?
Use ``point_adjusted_precision()`` or ``PAP()``.

.. math::

    \mathrm{PAP}_k = \frac{TP_k}{TP_k+FP}

A true event gets filled only when the percentage of flagged samples strictly
exceeds k. The default of 0 expands any hit to the full event. False positives remain
unchanged :cite:`kim2022rigorous`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.PAP(k=0), 4))  # 0.8

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
