MCC - Matthews Correlation Coefficient
======================================

How strongly do the binary decisions correlate with the labels?
Use ``matthews_correlation_coefficient()`` or ``MCC()``.

.. math::

    \mathrm{MCC} = \frac{TP\cdot TN-FP\cdot FN}
    {\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}

The coefficient ranges from -1 for inverse predictions to 1 for perfect agreement
when both classes occur. Constant predictions give an undefined denominator and use
``zero_division``.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.MCC(), 4))  # 0.2582

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
