MQL - Mean Quantile Loss
========================

How well does the entire set of predicted quantiles fit?
Use ``mean_quantile_loss()`` or ``MQL()``.

.. math::

    \mathrm{MQL} = A\left[\frac{1}{Q}\sum_{j=1}^Q L_{q_j}(y_h-f_{hj})\right]

Each of the Q levels gets equal weight. The function L is the pinball loss in
:doc:`MPL`. This convention retains the original scale of pinball loss. For a
symmetric grid including the median, :doc:`WIS` is twice this value.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [[1, 3, 5], [2, 4, 5]], quantiles=[0.25, 0.5, 0.75])
    print(round(metric.MQL(), 4))  # 0.7083

See :doc:`../forecasting` for shapes, horizon averages and output options.
