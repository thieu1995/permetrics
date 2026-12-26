IQR - Return interquartile range
================================

Interquartile range of undiscounted episode returns.
Use ``return_interquartile_range()`` or ``IQR()``.

.. math::

    Q(0.75)-Q(0.25)

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.IQR(), 5))  # 2.25

See :doc:`../reinforcement` for notation, input formats and edge cases.
