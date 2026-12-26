R - Recall at k
===============

How much of the relevant collection did the search return by rank k?
Use ``recall_at_k()`` or ``R()``.

.. math::

    R@k = \frac{1}{R}\sum_{i=1}^{k} h_i

Here R counts all relevant items, including those absent from the returned
list. The numerator counts hits in the prefix. R equal to zero gives the
configured fallback. See :cite:`manning2008ir`.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 0, 0], [3, 5, 4, 2, 1])
    print(round(metric.R(k=2), 4))  # 0.5

See :doc:`../ranking` for input formats and query aggregation.
