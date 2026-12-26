MEDR - Median return
====================

Median undiscounted episode return.
Use ``median_return()`` or ``MEDR()``.

.. math::

    \operatorname{median}_i G_i(1)

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.MEDR(), 5))  # 3.5

See :doc:`../reinforcement` for notation, input formats and edge cases.
