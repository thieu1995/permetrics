RP - R-Precision
================

Measure precision at a query-specific depth equal to the number of relevant items.
Use ``r_precision()`` or ``RP()``.

.. math::

    P@R = \frac{1}{R}\sum_{i=1}^{R} h_i

R is the total relevant count. Missing positions contribute zero hits.
Queries with R equal to zero use the configured fallback. This cutoff
balances precision and recall :cite:`manning2008ir`.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 0, 0], [3, 5, 4, 2, 1])
    print(round(metric.RP(), 4))  # 0.5

See :doc:`../ranking` for input formats and query aggregation.
