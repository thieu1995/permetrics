ESS - Effective sample size
===========================

Effective number of trajectories from the concentration of their importance weights.
Use ``effective_sample_size()`` or ``ESS()``.

.. math::

    \frac{(\sum_i w_i)^2}{\sum_i w_i^2}

The two trajectories have final importance weights 1 and 0.5.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric(
        [[1, 2], [3, 4]], gamma=0.5,
        behavior_probs=[[0.5, 1], [1, 1]],
        target_probs=[[1, 0.5], [0.5, 1]],
    )
    print(round(metric.ESS(), 5))  # 1.8

See :doc:`../reinforcement` for notation, input formats and edge cases.
