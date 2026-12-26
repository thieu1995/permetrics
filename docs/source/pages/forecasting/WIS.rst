WIS - Weighted Interval Score
=============================

How accurate are several central intervals and the median together?
Use ``weighted_interval_score()`` or ``WIS()``.

.. math::

    \mathrm{WIS}=\frac{\tfrac12 A[|y_h-f_{h,0.5}|]+
    \sum_{k=1}^{K}\tfrac{\alpha_k}{2}\mathrm{IS}_{\alpha_k}}{K+1/2}

For each lower level q, use its complement 1-q as the upper level and twice q as the
tail probability. With the weights of :cite:`bracher2021interval`, this equals twice
:doc:`MQL`. Here the interval has 50% nominal coverage.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [[1, 3, 5], [2, 4, 5]], quantiles=[0.25, 0.5, 0.75])
    print(round(metric.WIS(), 4))  # 1.4167

See :doc:`../forecasting` for shapes, horizon averages and output options.
