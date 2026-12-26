RPS - Reward per step
=====================

Total reward divided by the number of observed steps.
Use ``reward_per_step()`` or ``RPS()``.

.. math::

    \frac{\sum_i G_i(1)}{\sum_i T_i}

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.RPS(), 5))  # 1.625

See :doc:`../reinforcement` for notation, input formats and edge cases.
