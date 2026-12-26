IS - Interval Score
===================

What is the trade-off between interval width and missed observations?
Use ``interval_score()`` or ``IS()``.

.. math::

    \mathrm{IS}_{\alpha}=A\left[u_h-l_h+\frac{2}{\alpha}
    \left((l_h-y_h)_++(y_h-u_h)_+\right)\right]

The positive part of x is the larger of x and zero. The Winkler score penalizes the
distance outside a central interval :cite:`bracher2021interval`. A miss of one at 80%
nominal coverage adds 10 to that step's width.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], lower=[1, 2], upper=[5, 5])
    print(round(metric.IS(alpha=0.2), 4))  # 8.5

See :doc:`../forecasting` for shapes, horizon averages and output options.
