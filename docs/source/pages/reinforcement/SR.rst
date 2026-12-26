SR - Success rate
=================

Fraction of episodes with an explicit success flag or a return reaching a threshold.
Use ``success_rate()`` or ``SR()``.

.. math::

    \frac1n\sum_i I(\mathrm{success}_i)

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.SR(), 5))  # 0.75

See :doc:`../reinforcement` for notation, input formats and edge cases.
