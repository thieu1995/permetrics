SCC - Spearman Rank Correlation
===============================

Measure monotonic association between relevance grades and model scores.
Use ``spearman_rank_correlation()`` or ``SCC()``.

.. math::

    \rho_s = \mathrm{corr}(\mathrm{rank}(y),\mathrm{rank}(s))

Rank grades and scores separately, using the average position for tied
values. Compute their Pearson correlation within each query. A constant
sequence makes the correlation undefined. See `SciPy spearmanr <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html>`_.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 2, 3], [1, 3, 2])
    print(round(metric.SCC(), 4))  # 0.5

See :doc:`../ranking` for input formats and query aggregation.
