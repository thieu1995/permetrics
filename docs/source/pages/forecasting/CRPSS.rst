CRPSS - Continuous Ranked Probability Skill Score
=================================================

How much does one ensemble improve on another?
Use ``continuous_ranked_probability_skill_score()`` or ``CRPSS()``.

.. math::

    \mathrm{CRPSS}=1-\frac{\mathrm{CRPS}_f}{\mathrm{CRPS}_b}

Compare horizon means of :doc:`CRPS`. A positive value indicates an improvement. The
reference ensemble b can have a different size. Here its single member gives an
average error of 3.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [[1, 3], [3, 5]], y_benchmark=[[4], [2]])
    print(round(metric.CRPSS(), 4))  # 0.6667

See :doc:`../forecasting` for shapes, horizon averages and output options.
