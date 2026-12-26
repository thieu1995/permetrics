RMSE - Root Mean Squared Error
==============================

How much do large misses affect the forecast?
Use ``root_mean_squared_error()`` or ``RMSE()``.

.. math::

    \mathrm{RMSE} = \sqrt{A[(y_h-f_h)^2]}

The square root is taken separately for each series before averaging across series.
A large miss has more influence here than in :doc:`MAE`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4])
    print(round(metric.RMSE(), 4))  # 1.5811

See :doc:`../forecasting` for shapes, horizon averages and output options.
