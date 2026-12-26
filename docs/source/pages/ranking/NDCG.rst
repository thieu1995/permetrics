NDCG - Normalized Discounted Cumulative Gain
============================================

Compare discounted gain with the best achievable gain at the same cutoff.
Use ``normalized_discounted_cumulative_gain()`` or ``NDCG()``.

.. math::

    NDCG@k = \frac{DCG@k}{IDCG@k}

Ideal DCG sorts every judged grade in descending order, including missed
items :cite:`jarvelin2002gain`. A zero ideal yields the configured fallback.
Use ``gain="exponential"`` for :math:`2^y-1`. Both rankings use the same gain.
For equal scores, average gains across the tied block before applying k
:cite:`mcsherry2008ties`. In the example the first two items tie for rank 1.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([0, 2, 1], [0.9, 0.9, 0.2])
    print(round(metric.NDCG(k=1), 4))  # 0.5
    print(metric.NDCG(k=1, ignore_ties=True))  # 0.0

See :doc:`../ranking` for input formats and query aggregation.
