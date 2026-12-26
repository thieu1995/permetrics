APS - Average Precision
=======================

What precision accompanies each increase in recall?
Use ``average_precision_score()`` or ``APS()``.

.. math::

    \mathrm{AP} = \sum_i (R_i-R_{i-1}) P_i

Starting at zero recall, add a group of tied scores at each threshold. Use the
precision after each group. :doc:`PRAUC` instead uses the average of adjacent
precisions.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.APS(), 4))  # 0.8542

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
