RF1 - Range F1 Score
====================

How well does the detector balance range coverage and alert quality?
Use ``range_f1_score()`` or ``RF1()``.

.. math::

    \mathrm{RF1} = \frac{2\,\mathrm{RP}\,\mathrm{RR}}{\mathrm{RP}+\mathrm{RR}}

Combine :doc:`RP` and :doc:`RR`. The two sides use separate existence rewards and
position weights. Use ``alpha`` and ``bias`` for recall, and ``precision_alpha`` and
``precision_bias`` for precision.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RF1(), 4))  # 0.7059

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
