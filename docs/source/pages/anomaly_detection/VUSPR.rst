VUSPR - Volume Under the PR Surface
===================================

How well does the precision-recall trade-off hold across timing tolerances?
Use ``vus_pr()`` or ``VUSPR()``.

.. math::

    \mathrm{VUSPR}(B)=\frac{1}{B+1}\sum_{b=0}^{B}\mathrm{RAUCPR}(b)

Average :doc:`RAUCPR` over integer widths from zero through B
:cite:`paparrizos2022volume`. With B = 4, the five widths yield per-side radii 0, 0,
1, 1 and 2. A larger B increases evaluation time.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.VUSPR(max_buffer_size=4), 4))  # 0.9084

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
