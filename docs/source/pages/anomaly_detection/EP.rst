EP - Event Precision
====================

How many alert runs touch a true incident?
Use ``event_precision()`` or ``EP()``.

.. math::

    \mathrm{EP} = \frac{1}{|\mathcal A|}\sum_{a\in\mathcal A}
    \mathbf{1}\{\exists e\in\mathcal E:\ a\cap e\ne\emptyset\}

Each contiguous alert run a gets one vote. Both runs in the example touch an event
e. A run can extend into normal samples and still earn full credit. Use :doc:`RP` to
account for those extensions.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.EP(), 4))  # 1.0

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
