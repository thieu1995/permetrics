BS - Brier score
================

Inverse-censoring weighted squared error of survival probabilities at each horizon.
Use ``brier_score()`` or ``BS()``.

.. math::

    \frac{1}{n}\sum_i W_i(t)(s_i(t)-I(T_i>t))^2

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(metric.BS().round(5).tolist())  # [0.04, 0.11125]

See :doc:`../survival_analysis` for notation, input formats and edge cases.
