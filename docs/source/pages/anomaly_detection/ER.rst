ER - Event Recall
=================

How many incidents did the detector find at least once?
Use ``event_recall()`` or ``ER()``.

.. math::

    \mathrm{ER} = \frac{1}{|\mathcal E|}\sum_{e\in\mathcal E}
    \mathbf{1}\{\exists a\in\mathcal A:\ e\cap a\ne\emptyset\}

One alert within each incident suffices. All incidents count equally regardless of
duration. An alert spanning multiple incidents can detect all of them. Use :doc:`RR`
for partial coverage.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.ER(), 4))  # 1.0

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
