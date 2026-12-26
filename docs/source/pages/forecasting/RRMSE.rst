RRMSE - Relative Root Mean Squared Error
========================================

How much of the benchmark RMSE remains?
Use ``relative_root_mean_squared_error()`` or ``RRMSE()``.

.. math::

    \mathrm{RRMSE}=\sqrt{\frac{A[(y_h-f_h)^2]}{A[(y_h-b_h)^2]}}

Use aligned forecasts b as the reference. Values below one indicate lower RMSE than
the benchmark. A perfect benchmark gives an undefined ratio.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_benchmark=[4, 2])
    print(round(metric.RRMSE(), 4))  # 0.5

See :doc:`../forecasting` for shapes, horizon averages and output options.
