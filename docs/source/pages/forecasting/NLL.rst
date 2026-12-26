NLL - Gaussian Negative Log Likelihood
======================================

How much probability density does a Gaussian forecast assign to the observations?
Use ``gaussian_negative_log_likelihood()`` or ``NLL()``.

.. math::

    \mathrm{NLL}=A\left[\frac12\log(2\pi)+\log\sigma_h+
    \frac{(y_h-\mu_h)^2}{2\sigma_h^2}\right]

Use a strictly positive standard deviation and natural logarithms. The normalization
constant is included. Densities can exceed one so a negative score is possible.
Compare forecasts in the same units.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], sigma=1)
    print(round(metric.NLL(), 4))  # 2.1689

See :doc:`../forecasting` for shapes, horizon averages and output options.
