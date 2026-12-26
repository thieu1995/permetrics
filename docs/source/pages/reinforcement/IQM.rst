IQM - Interquartile mean
========================

Mean of pooled scores after trimming a quarter of the observations from each end.
Use ``interquartile_mean()`` or ``IQM()``.

.. math::

    \frac{\sum_{i=k+1}^{N-k}s_{(i)}}{N-2k},\quad k=\lfloor N/4\rfloor

Each row is a run on three tasks. The baseline uses three independent runs.

.. code-block:: python

    from permetrics import ReinforcementMetric

    scores = [[1, 2, 7], [1, 5, 10]]
    baseline = [[0, 4, 6], [1, 3, 10], [2, 2, 9]]
    metric = ReinforcementMetric(scores=scores, baseline=baseline, lower=0, upper=10)
    print(round(metric.IQM(), 5))  # 3.75

See :doc:`../reinforcement` for notation, input formats and edge cases.
