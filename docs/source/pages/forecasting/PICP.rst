PICP - Prediction Interval Coverage Probability
===============================================

How often does the central prediction interval cover the observation?
Use ``prediction_interval_coverage_probability()`` or ``PICP()``.

.. math::

    \mathrm{PICP}=A[\mathbf{1}\{l_h\le y_h\le u_h\}]

Both bounds are inclusive. Compare empirical coverage to the nominal level and
report :doc:`MPIW` alongside it. Here only the first interval covers its observation.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], lower=[1, 2], upper=[5, 5])
    print(round(metric.PICP(), 4))  # 0.5

See :doc:`../forecasting` for shapes, horizon averages and output options.
