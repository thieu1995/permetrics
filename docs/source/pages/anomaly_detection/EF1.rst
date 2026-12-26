EF1 - Event F1 Score
====================

How well do alert runs and incidents match by any overlap?
Use ``event_f1_score()`` or ``EF1()``.

.. math::

    \mathrm{EF1} = \frac{2\,\mathrm{EP}\,\mathrm{ER}}{\mathrm{EP}+\mathrm{ER}}

Every predicted run touches an incident and every incident has a hit. This produces
a perfect event F1 even though two anomalous samples are missed. :doc:`RF1` accounts
for the extent of coverage.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.EF1(), 4))  # 1.0

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
