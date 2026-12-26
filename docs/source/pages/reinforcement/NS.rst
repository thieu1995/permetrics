NS - Normalized score
=====================

Mean score relative to lower and upper task anchors, without clipping.
Use ``normalized_score()`` or ``NS()``.

.. math::

    \frac1N\sum_{a,j}\frac{s_{aj}-l_j}{h_j-l_j}

Each row is a run on three tasks. The baseline uses three independent runs.

.. code-block:: python

    from permetrics import ReinforcementMetric

    scores = [[1, 2, 7], [1, 5, 10]]
    baseline = [[0, 4, 6], [1, 3, 10], [2, 2, 9]]
    metric = ReinforcementMetric(scores=scores, baseline=baseline, lower=0, upper=10)
    print(round(metric.NS(), 5))  # 0.43333

See :doc:`../reinforcement` for notation, input formats and edge cases.
