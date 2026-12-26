RS - Recall
===========

What fraction of anomalous samples triggered an alert?
Use ``recall_score()`` or ``RS()``.

.. math::

    R = \frac{TP}{TP+FN}

Two of four anomalous samples triggered alerts. Both incidents were detected, so
:doc:`ER` is one despite a point recall of one half.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RS(), 4))  # 0.5

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
