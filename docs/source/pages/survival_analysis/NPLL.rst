NPLL - Negative Cox partial log likelihood
==========================================

Mean negative Cox partial log likelihood per event, with Breslow ties and log-risk scores.
Use ``negative_partial_log_likelihood()`` or ``NPLL()``.

.. math::

    \frac{1}{\sum_i\delta_i}\sum_{i:\delta_i=1}\left(\log\sum_{j:T_j\ge T_i}e^{r_j}-r_i\right)

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(round(metric.NPLL(), 5))  # 0.58448

See :doc:`../survival_analysis` for notation, input formats and edge cases.
