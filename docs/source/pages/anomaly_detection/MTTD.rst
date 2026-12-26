MTTD - Mean Time to Detect
==========================

How long after the start of an incident does the first alert arrive?
Use ``mean_time_to_detect()`` or ``MTTD()``.

.. math::

    \mathrm{MTTD} = \frac{1}{|D|}\sum_{e\in D}
    \left(\min\{t\in e:\hat y_t=1\}-\min e\right)

D contains only detected events. Delays are measured in samples. One event is
detected one sample late and one immediately. No detected events gives positive
infinity. Always report :doc:`ER` alongside delay to expose misses.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.MTTD(), 4))  # 0.5

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
