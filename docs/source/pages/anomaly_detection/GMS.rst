GMS - Geometric Mean Score
==========================

Does the detector perform well on both classes?
Use ``g_mean_score()`` or ``GMS()``.

.. math::

    \mathrm{GMS} = \sqrt{\frac{TP}{TP+FN}\frac{TN}{TN+FP}}

Take the geometric mean of :doc:`RS` and :doc:`SS`. The score falls to zero when
either class has no correct decisions and both classes occur.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.GMS(), 4))  # 0.6124

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
