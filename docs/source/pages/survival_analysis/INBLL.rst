INBLL - Integrated negative binomial log likelihood
===================================================

Trapezoidal average of the negative binomial log likelihood over the supplied grid.
Use ``integrated_negative_binomial_log_likelihood()`` or ``INBLL()``.

.. math::

    \frac{1}{t_K-t_1}\int_{t_1}^{t_K} NBLL(t)\,dt

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(round(metric.INBLL(), 5))  # 0.24883

See :doc:`../survival_analysis` for notation, input formats and edge cases.
