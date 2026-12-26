ACE - Average Coverage Error
============================

Does the interval cover too few or too many observations?
Use ``average_coverage_error()`` or ``ACE()``.

.. math::

    \mathrm{ACE}=\mathrm{PICP}-(1-\alpha)

This signed convention gives negative values for undercoverage. One hit out of two
is 30 percentage points below the requested 80% coverage.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], lower=[1, 2], upper=[5, 5])
    print(round(metric.ACE(alpha=0.2), 4))  # -0.3

See :doc:`../forecasting` for shapes, horizon averages and output options.
