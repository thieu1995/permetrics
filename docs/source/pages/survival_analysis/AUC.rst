AUC - Cumulative dynamic AUC
============================

Compare cumulative cases to dynamic controls using inverse censoring weights.
Use ``cumulative_dynamic_auc()`` or ``AUC()``.

.. math::

    \frac{\sum_{i\in C_t,j\in D_t} h(r_i,r_j)/G(T_i)}{|D_t|\sum_{i\in C_t}1/G(T_i)}

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(metric.AUC().round(5).tolist())  # [1.0, 0.4]

See :doc:`../survival_analysis` for notation, input formats and edge cases.
