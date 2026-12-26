Anomaly Detection Metrics
=========================

Anomaly labels use 1 for unusual observations. Use raw detector scores to
evaluate rankings. Decision metrics raise an alert at the threshold or above.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric([0, 1, 1, 0], [0.1, 0.3, 0.9, 0.2])
    print(metric.RS())  # 0.5
    print(metric.ER())  # 1.0
    print(metric.MTTD())  # 1.0
    print(metric.precision_at_k(k=2))  # 1.0

This detector hits the two-step event on its second sample. When lower
scores are more anomalous, reverse the comparison and set an appropriate cutoff.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric([0, 1, 0], [0.1, -0.7, 0.3], threshold=0, higher_is_anomaly=False)
    print(metric.get_metrics_by_list_names(["F1S", "AUC"]))  # {'F1S': 1.0, 'AUC': 1.0}

See :doc:`/pages/anomaly_detection` for event boundaries, alert budgets and range metrics.
