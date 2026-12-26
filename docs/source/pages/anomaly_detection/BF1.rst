BF1 - Best F1 Score
===================

Which observed cutoff maximizes point F1 on a validation stream?
Use ``best_f1_score()`` or ``BF1()``.

.. math::

    \mathrm{BF1} = \max_{t\in\{s_1,\ldots,s_N\}} F_1(t)

Use ``best_f1_threshold()`` to retrieve the strictest maximizing cutoff, 0.2 in this
example. The search considers all distinct scores. Fix the validation threshold
before evaluating test predictions to avoid optimistic estimates.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.BF1(), 4))  # 0.8

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
