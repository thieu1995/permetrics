F1K - F1 at K
=============

How well does the top-k alert list balance precision and recall?
Use ``f1_at_k()`` or ``F1K()``.

.. math::

    \mathrm{F1@}k = \frac{2H_k}{k+P}

Here H denotes the number of positives among the k selected records and P is the
total number of anomalies. The first two records catch two out of four anomalies.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.F1K(k=2), 4))  # 0.6667

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
