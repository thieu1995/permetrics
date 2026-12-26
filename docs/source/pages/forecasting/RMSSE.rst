RMSSE - Root Mean Squared Scaled Error
======================================

How large is the forecast RMSE relative to the seasonal naive RMSE?
Use ``root_mean_squared_scaled_error()`` or ``RMSSE()``.

.. math::

    \mathrm{RMSSE} = \sqrt{\frac{A[(y_h-f_h)^2]}
    {(T-m)^{-1}\sum_{t=m+1}^{T}(x_t-x_{t-m})^2}}

The denominator uses history x at lag m. With ``trim_leading_zeros=True``, each
column starts at its first nonzero value and retains later zeros. This supports
demand forecasting as in :cite:`makridakis2022m5`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_train=[0, 2, 4])
    print(round(metric.RMSSE(), 4))  # 0.7906

See :doc:`../forecasting` for shapes, horizon averages and output options.
