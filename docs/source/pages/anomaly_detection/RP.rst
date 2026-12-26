RP - Range Precision
====================

What fraction of each alert run is supported by actual anomalies?
Use ``range_precision()`` or ``RP()``.

.. math::

    \mathrm{RP} = \frac{1}{|\mathcal A|}\sum_{a\in\mathcal A}
    \left(\alpha\,\mathbf{1}\{c_a>0\}+(1-\alpha)\gamma(c_a)\,\omega_a\right)

For alert run a, c counts intersecting events and omega measures the
position-weighted fraction covered by them. Gamma optionally penalizes merged events
:cite:`tatbul2018precision`. Here the two runs have coverage 1 and 0.5.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RP(), 4))  # 0.75

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
