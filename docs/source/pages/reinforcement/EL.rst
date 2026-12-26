EL - Mean episode length
========================

Average number of observed steps per episode.
Use ``mean_episode_length()`` or ``EL()``.

.. math::

    \frac1n\sum_i T_i

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.EL(), 5))  # 2.0

See :doc:`../reinforcement` for notation, input formats and edge cases.
