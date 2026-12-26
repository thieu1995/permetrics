FBS - F-beta Score
==================

Should missing anomalies carry more weight than raising false alarms?
Use ``fbeta_score()`` or ``FBS()``.

.. math::

    F_\beta = \frac{(1+\beta^2)TP}{(1+\beta^2)TP+FP+\beta^2 FN}

Choose a finite nonnegative beta. The default of 1 gives :doc:`F1S`. With beta set
to 2 each missed sample contributes four times as much to the denominator as each
false positive.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.FBS(beta=2), 4))  # 0.5263

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
