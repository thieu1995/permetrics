BAS - Balanced Accuracy
=======================

How accurate are the decisions when both classes have equal importance?
Use ``balanced_accuracy_score()`` or ``BAS()``.

.. math::

    \mathrm{BAS} = \frac{1}{2}\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right)

Average sensitivity and specificity. Here they are 0.5 and 0.75. If either class is
absent its undefined term uses ``zero_division``.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.BAS(), 4))  # 0.625

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
