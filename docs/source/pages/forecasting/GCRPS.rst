GCRPS - Gaussian Continuous Ranked Probability Score
====================================================

What is the CRPS of a normal predictive distribution?
Use ``gaussian_continuous_ranked_probability_score()`` or ``GCRPS()``.

.. math::

    z_h=\frac{y_h-\mu_h}{\sigma_h},\qquad
    \mathrm{GCRPS}=A\left[\sigma_h\left(z_h(2\Phi(z_h)-1)
    +2\phi(z_h)-\frac{1}{\sqrt{\pi}}\right)\right]

Phi and phi denote the standard normal distribution and density functions
:cite:`gneiting2007proper`. Use the forecast mean and standard deviation. At zero
spread the score reduces to absolute error.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [2, 6], sigma=1)
    print(round(metric.GCRPS(), 4))  # 0.2337

See :doc:`../forecasting` for shapes, horizon averages and output options.
