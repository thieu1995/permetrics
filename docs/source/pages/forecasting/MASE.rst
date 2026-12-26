MASE - Mean Absolute Scaled Error
=================================

How does the forecast MAE compare with past seasonal changes?
Use ``mean_absolute_scaled_error()`` or ``MASE()``.

.. math::

    d_1=\frac{1}{T-m}\sum_{t=m+1}^{T}|x_t-x_{t-m}|,\qquad
    \mathrm{MASE}=\frac{A[|y_h-f_h|]}{d_1}

The T values of x are training observations. Their mean lag-m change is 2 in the
example. Values below one beat this historical error scale
:cite:`hyndman2006another`. To compare forecasts on the same horizon use :doc:`RMAE`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_train=[0, 2, 4])
    print(round(metric.MASE(), 4))  # 0.75

See :doc:`../forecasting` for shapes, horizon averages and output options.
