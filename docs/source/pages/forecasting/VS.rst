VS - Variogram Score
====================

Do ensemble members reproduce differences between locations or series?
Use ``variogram_score()`` or ``VS()``.

.. math::

    \mathrm{VS}_p=A\left[\sum_{i,j}\left(
    |y_{hi}-y_{hj}|^p-\frac1M\sum_k |x_{hik}-x_{hjk}|^p
    \right)^2\right]

All ordered pairs of series have unit weight. Member k must have the same meaning
for every series. Choose p strictly between 0 and 2, with default 0.5
:cite:`scheuerer2015variogram`. A common shift of all series leaves this score
unchanged. Pair it with :doc:`ES`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([[0, 0]], [[[0, 2], [2, 0]]])
    print(round(metric.VS(), 4))  # 4.0

See :doc:`../forecasting` for shapes, horizon averages and output options.
