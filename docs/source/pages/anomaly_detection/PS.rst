PS - Precision
==============

How many alerts actually correspond to anomalous samples?
Use ``precision_score()`` or ``PS()``.

.. math::

    P = \frac{TP}{TP+FP}

Two of the three alerts are correct. This point score counts each alerting sample,
including repeated alerts during a single incident. Use :doc:`EP` to count alert
runs.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.PS(), 4))  # 0.6667

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
