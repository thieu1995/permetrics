F1S - F1 Score
==============

How well does the detector balance point precision and recall?
Use ``f1_score()`` or ``F1S()``.

.. math::

    F_1 = \frac{2TP}{2TP+FP+FN}

Each missed sample and false alarm contributes to the denominator. The example has
two true positives, one false positive and two false negatives. :doc:`PAF1`
separately measures the effect of filling detected events.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.F1S(), 4))  # 0.5714

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
