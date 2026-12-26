PROFILE - Performance profile
=============================

Fraction of run-task scores strictly exceeding one or more thresholds.
Use ``performance_profile()`` or ``PROFILE()``.

.. math::

    \frac1N\sum_{a,j}I(s_{aj}>\tau)

Each row is a run on three tasks. The baseline uses three independent runs.

.. code-block:: python

    from permetrics import ReinforcementMetric

    scores = [[1, 2, 7], [1, 5, 10]]
    baseline = [[0, 4, 6], [1, 3, 10], [2, 2, 9]]
    metric = ReinforcementMetric(scores=scores, baseline=baseline, lower=0, upper=10)
    print(round(metric.PROFILE(), 5))  # 0.66667

See :doc:`../reinforcement` for notation, input formats and edge cases.
