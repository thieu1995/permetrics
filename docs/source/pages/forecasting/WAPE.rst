WAPE - Weighted Absolute Percentage Error
=========================================

What fraction of total observed volume is missed?
Use ``weighted_absolute_percentage_error()`` or ``WAPE()``.

.. math::

    \mathrm{WAPE} = \frac{A[|y_h-f_h|]}{A[|y_h|]}

The result is a ratio. Individual observations can be zero. A zero denominator makes
the ratio undefined. The example misses 3 units out of 8.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4])
    print(round(metric.WAPE(), 4))  # 0.375

See :doc:`../forecasting` for shapes, horizon averages and output options.
