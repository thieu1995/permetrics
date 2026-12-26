MWQL - Mean Weighted Quantile Loss
==================================

How large is quantile loss relative to demand?
Use ``mean_weighted_quantile_loss()`` or ``MWQL()``.

.. math::

    \mathrm{MWQL} = \frac{2\,\mathrm{MQL}}{A[|y_h|]}

The factor of two makes the score equal to :doc:`WAPE` for a grid containing only
the median. Each series uses its own absolute demand. The ratio is undefined for
all-zero demand.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [[1, 3, 5], [2, 4, 5]], quantiles=[0.25, 0.5, 0.75])
    print(round(metric.MWQL(), 4))  # 0.3542

See :doc:`../forecasting` for shapes, horizon averages and output options.
