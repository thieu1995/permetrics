PAF1 - Point-Adjusted F1 Score
==============================

How much does expanding detected events change point F1?
Use ``point_adjusted_f1_score()`` or ``PAF1()``.

.. math::

    \mathrm{PAF1}_k = \frac{2TP_k}{P+TP_k+FP}

P counts all anomalous samples. With k = 0, the detector receives credit for all
four anomalous samples despite hitting only two. Setting k = 100 reproduces
:doc:`F1S`. Report the cutoff alongside the score :cite:`kim2022rigorous`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.PAF1(k=0), 4))  # 0.8889

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
