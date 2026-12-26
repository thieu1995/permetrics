Reinforcement Learning Metrics
==============================

Compare average return with discounted return on two episodes of different lengths.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric([[1, 2], [4]], gamma=0.5, successes=[0, 1])
    print(metric.ER())  # 3.5
    print(metric.DR())  # 3.0
    print(metric.SR())  # 0.5

See :doc:`/pages/reinforcement` for input options, formulas and examples.
