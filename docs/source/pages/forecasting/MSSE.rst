MSSE - Mean Squared Scaled Error
================================

How large is the forecast MSE on a historical scale?
Use ``mean_squared_scaled_error()`` or ``MSSE()``.

.. math::

    d_2=\frac{1}{T-m}\sum_{t=m+1}^{T}(x_t-x_{t-m})^2,\qquad
    \mathrm{MSSE}=\frac{A[(y_h-f_h)^2]}{d_2}

Use only training observations for x. The example has a squared error of 2.5 on
average and a historical scale of 4. :doc:`RMSSE` takes the square root of this
ratio.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_train=[0, 2, 4])
    print(round(metric.MSSE(), 4))  # 0.625

See :doc:`../forecasting` for shapes, horizon averages and output options.
