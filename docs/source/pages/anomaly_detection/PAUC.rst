PAUC - Standardized Partial ROC AUC
===================================

How well does the detector rank anomalies at low false positive rates?
Use ``partial_roc_auc_score()`` or ``PAUC()``.

.. math::

    B=\int_0^u \mathrm{TPR}(x)\,dx,\qquad
    \mathrm{PAUC}=\frac12\left(1+\frac{B-u^2/2}{u-u^2/2}\right)

Set u with ``max_fpr`` in (0, 1]. The ROC curve is interpolated at u and
standardized following McClish. Random ranking has a reference value of 0.5. At u = 1
the result equals :doc:`AUC`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.PAUC(max_fpr=0.1), 4))  # 0.7368

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
