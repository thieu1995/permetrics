SMAPE - Symmetric Mean Absolute Percentage Error
================================================

How large are errors relative to both forecast and observation?
Use ``symmetric_mean_absolute_percentage_error()`` or ``SMAPE()``.

.. math::

    \mathrm{sMAPE} = 200\, A\left[\frac{|y_h-f_h|}{|y_h|+|f_h|}\right]

A pair of zeros contributes zero. Opposite signs give 200. This is the percentage
convention used in :doc:`OWA`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4])
    print(round(metric.SMAPE(), 4))  # 40.0

See :doc:`../forecasting` for shapes, horizon averages and output options.
