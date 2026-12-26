DR - Mean discounted return
===========================

Mean return with a discount reset at the start of each episode.
Use ``mean_discounted_return()`` or ``DR()``.

.. math::

    \frac1n\sum_i G_i(\gamma),\quad G_i(\gamma)=\sum_{t=0}^{T_i-1}\gamma^t r_{it}

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.DR(), 5))  # 2.0625

See :doc:`../reinforcement` for notation, input formats and edge cases.
