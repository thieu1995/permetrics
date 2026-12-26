IAUC - Integrated AUC
=====================

Average dynamic AUC using the drops in the evaluation Kaplan-Meier survival curve.
Use ``integrated_auc()`` or ``IAUC()``.

.. math::

    \frac{\sum_k AUC(t_k)(S(t_{k-1})-S(t_k))}{1-S(t_K)},\quad S(t_0)=1

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(round(metric.IAUC(), 5))  # 0.64

See :doc:`../survival_analysis` for notation, input formats and edge cases.
