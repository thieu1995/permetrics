RAK - Recall at K
=================

How many anomalies can the review team find within a fixed budget?
Use ``recall_at_k()`` or ``RAK()``.

.. math::

    \mathrm{R@}k = H_k/P

The top two records contain two of the P = 4 positives. The denominator includes
positives outside the budget. A missing positive class gives ``zero_division``.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RAK(k=2), 4))  # 0.5

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
