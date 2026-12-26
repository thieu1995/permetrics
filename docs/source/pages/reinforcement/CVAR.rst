CVAR - Lower-tail conditional value at risk
===========================================

Mean of the lowest alpha fraction of returns, including fractional boundary mass.
Use ``conditional_value_at_risk()`` or ``CVAR()``.

.. math::

    \frac{\sum_{i=1}^{k}G_{(i)}+(n\alpha-k)G_{(k+1)}}{n\alpha},\quad k=\lfloor n\alpha\rfloor

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.CVAR(), 5))  # 0.0

See :doc:`../reinforcement` for notation, input formats and edge cases.
