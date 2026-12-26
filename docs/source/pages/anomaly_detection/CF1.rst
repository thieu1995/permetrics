CF1 - Composite F1 Score
========================

Can a detector find events without raising excessive point alerts?
Use ``composite_f1_score()`` or ``CF1()``.

.. math::

    F_{c1}=\frac{2\,P_{\mathrm{point}}\,R_{\mathrm{event}}}
    {P_{\mathrm{point}}+R_{\mathrm{event}}}

Combine :doc:`PS` with :doc:`ER` as proposed by :cite:`garg2022evaluation`. In the
example the point precision of two thirds reduces the score despite perfect event
recall.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.CF1(), 4))  # 0.8

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
