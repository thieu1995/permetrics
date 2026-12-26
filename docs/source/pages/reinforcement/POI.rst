POI - Probability of improvement
================================

Average probability that a random run beats a baseline run on the same task, splitting ties.
Use ``probability_of_improvement()`` or ``POI()``.

.. math::

    \frac1{KAB}\sum_{j,a,b}\left[I(s_{aj}>u_{bj})+\tfrac12 I(s_{aj}=u_{bj})\right]

Each row is a run on three tasks. The baseline uses three independent runs.

.. code-block:: python

    from permetrics import ReinforcementMetric

    scores = [[1, 2, 7], [1, 5, 10]]
    baseline = [[0, 4, 6], [1, 3, 10], [2, 2, 9]]
    metric = ReinforcementMetric(scores=scores, baseline=baseline, lower=0, upper=10)
    print(round(metric.POI(), 5))  # 0.55556

See :doc:`../reinforcement` for notation, input formats and edge cases.
