RAUCROC - Range ROC AUC
=======================

How well do the anomaly scores rank events with a small timing tolerance?
Use ``range_roc_auc()`` or ``RAUCROC()``.

.. math::

    \mathrm{RAUCROC}(b)=\sum_i (F_i-F_{i-1})\,\frac{R_i+R_{i-1}}{2}

Use buffered false positive rate F and event-weighted recall R from the guide.
Include endpoints (0, 0) and (1, 1). A width of two adds one sample on either side of
each event. Even at width zero the event hit fraction affects recall
:cite:`paparrizos2022volume`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RAUCROC(buffer_size=2), 4))  # 0.927

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
