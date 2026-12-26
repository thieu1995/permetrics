LIFT - Lift at K
================

How concentrated are anomalies in the review queue?
Use ``lift_at_k()`` or ``LIFT()``.

.. math::

    \mathrm{Lift@}k = \frac{H_k/k}{P/N}

Divide :doc:`PAK` by the overall fraction of anomalies. A lift of 2 means the
selected records have twice the prevalence of the full dataset. With no positives the
result uses ``zero_division``.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.LIFT(k=2), 4))  # 2.0

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
