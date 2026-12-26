MRR - Mean Reciprocal Rank
==========================

Reward finding the first relevant item early.
Use ``mean_reciprocal_rank()`` or ``MRR()``.

.. math::

    RR_q@k = \begin{cases}1/r_q & r_q\le k\\0 & \text{otherwise}\end{cases},
    \qquad MRR@k = \frac{1}{Q}\sum_{q=1}^{Q}RR_q@k

The first relevant result has rank r. A query with no hit contributes zero.
Use ``multi_output="raw_values"`` for individual reciprocal ranks. Compare
:doc:`MAP` when multiple hits matter. See :cite:`mcsherry2008ties`.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([[1, 0], [1, 0]], [[0.9, 0.1], [0.2, 0.7]])
    print(round(metric.MRR(), 4))  # 0.75

See :doc:`../ranking` for input formats and query aggregation.
