HR - Hit Rate at k
==================

Did the top k results include at least one relevant item?
Use ``hit_rate_at_k()`` or ``HR()``.

.. math::

    HR@k = \frac{1}{Q}\sum_{q=1}^Q \mathbf{1}\{H_{q,k}>0\}

H counts hits per query among the first k results. The default score is
the fraction of queries with a hit, also known as Success@k. With one relevant
item per query, it agrees with :doc:`R`. See `ir-measures <https://ir-measur.es/en/latest/measures.html>`_.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 0, 0], [3, 5, 4, 2, 1])
    print(round(metric.HR(k=1), 4))  # 0.0

See :doc:`../ranking` for input formats and query aggregation.
