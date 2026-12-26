RMAE - Relative Mean Absolute Error
===================================

How does the forecast compare with a reference on the same horizon?
Use ``relative_mean_absolute_error()`` or ``RMAE()``.

.. math::

    \mathrm{RMAE}=\frac{A[|y_h-f_h|]}{A[|y_h-b_h|]}

Compute the two means before dividing. The reference b can be exact at individual
steps. A perfect reference over the whole horizon makes the ratio undefined. The
example halves the reference MAE.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_benchmark=[4, 2])
    print(round(metric.RMAE(), 4))  # 0.5

See :doc:`../forecasting` for shapes, horizon averages and output options.
