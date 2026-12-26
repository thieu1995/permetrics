WAPE - Weighted Absolute Percentage Error
=========================================

``weighted_absolute_percentage_error()`` measures total absolute error
relative to the total magnitude of the observations :cite:`kolassa2007mad`.
Each output column has its own denominator.

.. math::

    \mathrm{WAPE} = \frac{\sum_i |y_i-\hat y_i|}{\sum_i |y_i|}

The result is a ratio. Multiply by 100 for a percentage. Smaller values
are better and zero indicates an exact match when the denominator is positive.
Unlike a mean of per-sample percentages, WAPE can include individual zero
targets. If all targets are zero, the default fallback is ``1.0``.
Set ``finite_value`` to change it or ``force_finite=False`` for NaN or infinity.

.. code-block:: python

    from permetrics import RegressionMetric

    metric = RegressionMetric([0, 4, 6], [2, 4, 5])
    print(metric.WAPE())  # 0.3, or 30%

For limitations when comparing series with changing levels, see
`Hyndman's discussion of WAPE <https://robjhyndman.com/hyndsight/wape.html>`_.
