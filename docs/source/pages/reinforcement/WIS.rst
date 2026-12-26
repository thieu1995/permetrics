WIS - Weighted importance sampling
==================================

Self-normalized estimate using final trajectory weights.
Use ``weighted_importance_sampling()`` or ``WIS()``.

.. math::

    \frac{\sum_i w_i G_i(\gamma)}{\sum_i w_i}

The two trajectories have final importance weights 1 and 0.5.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric(
        [[1, 2], [3, 4]], gamma=0.5,
        behavior_probs=[[0.5, 1], [1, 1]],
        target_probs=[[1, 0.5], [0.5, 1]],
    )
    print(round(metric.WIS(), 5))  # 3.0

See :doc:`../reinforcement` for notation, input formats and edge cases.
