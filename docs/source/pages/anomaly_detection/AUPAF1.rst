AUPAF1 - Area Under the Point-Adjusted F1 Curve
===============================================

How sensitive is adjusted F1 to the required percentage of hits?
Use ``point_adjusted_f1_auc()`` or ``AUPAF1()``.

.. math::

    \mathrm{AUPAF1}=\frac{1}{100}\int_0^{100}\mathrm{PAF1}_k\,dk

Keep the detector threshold fixed. Integrate exactly over the steps where event
coverage changes the PA%K adjustment :cite:`kim2022rigorous`. Here adjusted F1 equals
8/9 for the first third of the domain and 4/7 for the rest.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.AUPAF1(), 4))  # 0.6772

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
