PRAUC - Precision-Recall AUC
============================

What is the area under the linearly interpolated precision-recall curve?
Use ``pr_auc_score()`` or ``PRAUC()``.

.. math::

    \mathrm{PRAUC} = \sum_i (R_i-R_{i-1})\frac{P_i+P_{i-1}}{2}

Start with precision 1 and recall 0. Each distinct score generates one threshold.
Equal scores enter together. With no positives this measure uses ``zero_division``.
Compare :doc:`APS` for the stepwise convention.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.PRAUC(), 4))  # 0.8354

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
