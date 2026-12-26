CRPS - Continuous Ranked Probability Score
==========================================

How well does an ensemble represent the observed outcome?
Use ``continuous_ranked_probability_score()`` or ``CRPS()``.

.. math::

    \mathrm{CRPS}=A\left[\frac1M\sum_i |x_{hi}-y_h|-
    \frac{1}{2M^2}\sum_{i,j}|x_{hi}-x_{hj}|\right]

Each x is one of M equally weighted draws. A single member gives absolute error.
With ``fair=True`` the denominator of the second term becomes twice M times (M-1) for
independent draws :cite:`ferro2014fair`. At least two members are then required.
Sorting the members avoids constructing a pairwise distance matrix.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [[1, 3], [3, 5]])
    print(round(metric.CRPS(), 4))  # 1.0

See :doc:`../forecasting` for shapes, horizon averages and output options.
