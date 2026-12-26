QR - Return quantile
====================

Linearly interpolated empirical quantile of episode returns.
Use ``return_quantile()`` or ``QR()``.

.. math::

    Q(q)

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.QR(), 5))  # 3.5

See :doc:`../reinforcement` for notation, input formats and edge cases.
