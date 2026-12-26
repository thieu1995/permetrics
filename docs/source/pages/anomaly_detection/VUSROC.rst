VUSROC - Volume Under the ROC Surface
=====================================

How does ROC performance vary over several time tolerances?
Use ``vus_roc()`` or ``VUSROC()``.

.. math::

    \mathrm{VUSROC}(B)=\frac{1}{B+1}\sum_{b=0}^{B}\mathrm{RAUCROC}(b)

Average :doc:`RAUCROC` over all integer buffer widths from zero through B
:cite:`paparrizos2022volume`. Include both endpoints. For a fair comparison, choose
the same maximum width for all models on the same stream.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.VUSROC(max_buffer_size=4), 4))  # 0.8858

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
