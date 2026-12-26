TIS - Trajectory-wise importance sampling
=========================================

Ordinary trajectory-wise importance sampling estimate of the target policy return.
Use ``trajectory_importance_sampling()`` or ``TIS()``.

.. math::

    \frac1n\sum_i w_i G_i(\gamma)

The two trajectories have final importance weights 1 and 0.5.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric(
        [[1, 2], [3, 4]], gamma=0.5,
        behavior_probs=[[0.5, 1], [1, 1]],
        target_probs=[[1, 0.5], [0.5, 1]],
    )
    print(round(metric.TIS(), 5))  # 2.25

See :doc:`../reinforcement` for notation, input formats and edge cases.
