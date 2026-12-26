RSTD - Return standard deviation
================================

Standard deviation of episode returns using the population convention by default.
Use ``return_standard_deviation()`` or ``RSTD()``.

.. math::

    \sqrt{\frac{1}{n-d}\sum_i(G_i(1)-\bar G)^2}

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.RSTD(), 5))  # 2.16506

See :doc:`../reinforcement` for notation, input formats and edge cases.
