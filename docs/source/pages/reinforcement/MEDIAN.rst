MEDIAN - Aggregate median
=========================

Median of per-task mean scores across runs.
Use ``aggregate_median()`` or ``MEDIAN()``.

.. math::

    \operatorname{median}_{j}\bar s_j

Each row is a run on three tasks. The baseline uses three independent runs.

.. code-block:: python

    from permetrics import ReinforcementMetric

    scores = [[1, 2, 7], [1, 5, 10]]
    baseline = [[0, 4, 6], [1, 3, 10], [2, 2, 9]]
    metric = ReinforcementMetric(scores=scores, baseline=baseline, lower=0, upper=10)
    print(round(metric.MEDIAN(), 5))  # 3.5

See :doc:`../reinforcement` for notation, input formats and edge cases.
