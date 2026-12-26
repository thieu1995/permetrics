MAE - Mean Absolute Error
=========================

How large is a typical miss in the original units?
Use ``mean_absolute_error()`` or ``MAE()``.

.. math::

    \mathrm{MAE} = A[|y_h-f_h|]

Errors of 1 and 2 give a mean absolute error of 1.5. For a common scale across
products use :doc:`MASE`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4])
    print(round(metric.MAE(), 4))  # 1.5

See :doc:`../forecasting` for shapes, horizon averages and output options.
