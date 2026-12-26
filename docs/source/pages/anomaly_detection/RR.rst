RR - Range Recall
=================

How well does each incident get covered by alerts?
Use ``range_recall()`` or ``RR()``.

.. math::

    \mathrm{RR} = \frac{1}{|\mathcal E|}\sum_{e\in\mathcal E}
    \left(\alpha\,\mathbf{1}\{c_e>0\}+(1-\alpha)\gamma(c_e)\,\omega_e\right)

For each true event e, c counts overlapping alert runs and omega is their
position-weighted coverage. Gamma can penalize fragmentation
:cite:`tatbul2018precision`. The first event has one hit in three samples and the
second is covered completely.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RR(), 4))  # 0.6667

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
