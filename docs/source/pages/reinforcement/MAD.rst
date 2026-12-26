MAD - Return median absolute deviation
======================================

Median absolute deviation of episode returns without a normality correction.
Use ``return_median_absolute_deviation()`` or ``MAD()``.

.. math::

    \operatorname{median}_i |G_i(1)-\operatorname{median}_j G_j(1)|

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.MAD(), 5))  # 1.5

See :doc:`../reinforcement` for notation, input formats and edge cases.
