PDIS - Per-decision importance sampling
=======================================

Per-decision estimate using action probability ratios up to each reward.
Use ``per_decision_importance_sampling()`` or ``PDIS()``.

.. math::

    \frac1n\sum_{i,t}\gamma^t w_{it}r_{it}

The two trajectories have final importance weights 1 and 0.5.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric(
        [[1, 2], [3, 4]], gamma=0.5,
        behavior_probs=[[0.5, 1], [1, 1]],
        target_probs=[[1, 0.5], [0.5, 1]],
    )
    print(round(metric.PDIS(), 5))  # 2.75

See :doc:`../reinforcement` for notation, input formats and edge cases.
