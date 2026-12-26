WPDIS - Weighted per-decision importance sampling
=================================================

Self-normalized per-decision estimate using a separate denominator at each step.
Use ``weighted_per_decision_importance_sampling()`` or ``WPDIS()``.

.. math::

    \sum_t\gamma^t\frac{\sum_i w_{it}r_{it}}{\sum_i w_{it}}

The two trajectories have final importance weights 1 and 0.5.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric(
        [[1, 2], [3, 4]], gamma=0.5,
        behavior_probs=[[0.5, 1], [1, 1]],
        target_probs=[[1, 0.5], [0.5, 1]],
    )
    print(round(metric.WPDIS(), 5))  # 2.73333

See :doc:`../reinforcement` for notation, input formats and edge cases.
