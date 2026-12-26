WRMSSE - Weighted Root Mean Squared Scaled Error
================================================

How do errors across a product hierarchy combine into one score?
Use ``weighted_root_mean_squared_scaled_error()`` or ``WRMSSE()``.

.. math::

    \mathrm{WRMSSE}=\frac{\sum_s v_s\,\mathrm{RMSSE}_s}{\sum_s v_s}

Provide the required aggregate and item series as columns. For M5-style scoring, use
lag 1, trim leading zeros and supply the revenue weights of the prepared series
:cite:`makridakis2022m5`. Without weights every column contributes equally. The
example gives the first product three times the weight of the second.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([[2, 5]], [[3, 7]], y_train=[[1, 0], [2, 4]])
    print(round(metric.WRMSSE(series_weight=[3, 1]), 4))  # 0.875

See :doc:`../forecasting` for shapes, horizon averages and output options.
