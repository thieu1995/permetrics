MPIW - Mean Prediction Interval Width
=====================================

How wide are the intervals in the original units?
Use ``mean_prediction_interval_width()`` or ``MPIW()``.

.. math::

    \mathrm{MPIW}=A[u_h-l_h]

Widths of 4 and 3 give a mean width of 3.5. Prefer narrower intervals when coverage
is comparable. Use :doc:`IS` to penalize misses as well.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], lower=[1, 2], upper=[5, 5])
    print(round(metric.MPIW(), 4))  # 3.5

See :doc:`../forecasting` for shapes, horizon averages and output options.
