RAUCPR - Range PR AUC
=====================

How precise are alerts when near misses receive partial credit?
Use ``range_pr_auc()`` or ``RAUCPR()``.

.. math::

    \mathrm{RAUCPR}(b)=\sum_i (R_i-R_{i-1})\,\frac{P_i+P_{i-1}}{2}

Integrate buffered precision P against event-weighted recall R starting from
precision 1 and recall 0. The width b controls the time tolerance. A threshold can
trigger a hit in two overlapping buffers :cite:`paparrizos2022volume`.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RAUCPR(buffer_size=2), 4))  # 0.9493

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
