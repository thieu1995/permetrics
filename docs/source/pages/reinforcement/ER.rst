ER - Mean episode return
========================

Mean undiscounted sum of rewards per episode.
Use ``mean_episode_return()`` or ``ER()``.

.. math::

    \frac1n\sum_i G_i(1)

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.ER(), 5))  # 3.25

See :doc:`../reinforcement` for notation, input formats and edge cases.
