NBLL - Negative binomial log likelihood
=======================================

Inverse-censoring weighted negative binomial log likelihood at each horizon.
Use ``negative_binomial_log_likelihood()`` or ``NBLL()``.

.. math::

    -\frac{1}{n}\left(\sum_{i\in C_t}\frac{\log(1-s_i(t))}{G(T_i)}+\sum_{j\in D_t}\frac{\log s_j(t)}{G(t)}\right)

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(metric.NBLL().round(5).tolist())  # [0.12771, 0.36995]

See :doc:`../survival_analysis` for notation, input formats and edge cases.
