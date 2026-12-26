PINAW - Prediction Interval Normalized Average Width
====================================================

How wide are the intervals relative to the observed range?
Use ``prediction_interval_normalized_average_width()`` or ``PINAW()``.

.. math::

    \mathrm{PINAW}=\frac{\mathrm{MPIW}}{\max_h y_h-\min_h y_h}

The range uses only observations with positive horizon weight. A flat evaluation
series gives an undefined ratio. This measure can exceed one. Check :doc:`PICP`
before comparing widths.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], lower=[1, 2], upper=[5, 5])
    print(round(metric.PINAW(), 4))  # 0.875

See :doc:`../forecasting` for shapes, horizon averages and output options.
