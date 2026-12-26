MSIS - Mean Scaled Interval Score
=================================

How can interval scores be compared across scales?
Use ``mean_scaled_interval_score()`` or ``MSIS()``.

.. math::

    \mathrm{MSIS}=\frac{\mathrm{IS}_{\alpha}}
    {(T-m)^{-1}\sum_{t=m+1}^{T}|x_t-x_{t-m}|}

Divide :doc:`IS` by the training scale of :doc:`MASE`. The historical differences of
x are both 2 in the example, halving the interval score of 8.5.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], lower=[1, 2], upper=[5, 5], y_train=[0, 2, 4])
    print(round(metric.MSIS(alpha=0.2), 4))  # 4.25

See :doc:`../forecasting` for shapes, horizon averages and output options.
