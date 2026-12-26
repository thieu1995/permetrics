CI - Harrell concordance index
==============================

Harrell concordance gives half credit to tied risk scores.
Use ``concordance_index()`` or ``CI()``.

.. math::

    \frac{\sum_{(i,j)\in P} h(r_i,r_j)}{|P|}

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(round(metric.CI(), 5))  # 0.75

See :doc:`../survival_analysis` for notation, input formats and edge cases.
