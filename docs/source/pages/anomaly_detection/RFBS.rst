RFBS - Range F-beta Score
=========================

How can the score give extra weight to range recall?
Use ``range_fbeta_score()`` or ``RFBS()``.

.. math::

    \mathrm{RF}_\beta = \frac{(1+\beta^2)\mathrm{RP}\,\mathrm{RR}}
    {\beta^2\mathrm{RP}+\mathrm{RR}}

Beta above one favors recall. Beta zero returns range precision. The example uses
two, so incomplete coverage of the longer event has more influence than in
:doc:`RF1`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RFBS(beta=2), 4))  # 0.6818

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
