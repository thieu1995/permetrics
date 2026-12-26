JSI - Jaccard Similarity Index
==============================

How much do the alerting and anomalous samples overlap?
Use ``jaccard_similarity_index()`` or ``JSI()``.

.. math::

    \mathrm{JSI} = \frac{TP}{TP+FP+FN}

Two of five samples in the union are true positives. Adding correctly classified
normal points leaves this score unchanged.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.JSI(), 4))  # 0.4

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
